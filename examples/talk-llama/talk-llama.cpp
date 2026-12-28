// ============================================================================
// talk-llama.cpp — голосовой ассистент: Whisper + LLaMA + XTTS.
//
// Назначение:
//   Голосовой диалог с локальной моделью LLaMA (Saiga-YandexGPT 8B).
//   Распознавание речи — Whisper. Синтез — XTTS (HTTP). Управление —
//   микрофон (VAD), клавиатура, горячие клавиши.
//
// Потоки:
//   run()                    — основной цикл: ввод, команды, генерация.
//   audio_input_thread_func  — микрофон, VAD, Whisper, barge-in.
//   input_thread_func        — чтение строк с клавиатуры.
//   keyboard_shortcut_func   — опрос горячих клавиш (Windows).
//   tts_worker_func          — очередь TtsRequest → HTTP к XTTS.
//
// Инварианты (И1–И6):
//   И1. n_past == embd_inp.size() — всегда, после любой операции,
//       меняющей KV (decode, K-shift, iSWA, reset, delete, regen,
//       close_assistant_turn).
//   И2. <|eot_id|> (bot_suffix) присутствует в KV тогда и только тогда,
//       когда следующий ход — новый user turn (не продолжение assistant
//       turn). При interrupted snapshot — без <|eot_id|>, при
//       auto-continue — без.
//   И3. g_last_tts_text содержит текст ПОСЛЕДНЕГО TTS-сообщения
//       (накопленного за текущий ход, либо заменённого командой).
//       Очищается в начале каждого хода (23.14).
//   И4. clear_snapshot_only() — сброс эпохи БЕЗ стирания речи и VAD.
//       clear_pending_and_snapshot() = clear_snapshot_only() + очистка
//       g_accumulated_text/g_display_text + g_force_vad_reset.
//       google — только clear_snapshot_only(); repeat — не сбрасывает
//       ничего (D2: repeat не меняет эпоху хода).
//   И5. audio_async ≥ max_segment_ms (30 с), иначе накопленный сегмент
//       физически не помещается в кольцевой буфер.
//   И6. Whisper получает сегмент ОТ speech_start_ms, а не фиксированный
//       voice_ms. Потолок — 30 с (размер audio_async).
//
// Прочие инварианты:
//   • TtsRequest = один HTTP-запрос. Разбиение на чанки — в 23.16.8.8.
//   • Прерывание ставит g_interrupt_reason и НЕ трогает TTS-очередь.
//     Чистка очереди при ПРЕРЫВАНИИ — только в 23.16.1 (единая точка);
//     команды «стоп»/regenerate/reset и пост-ходовая страховка (23.17)
//     чистят очередь явно своими точками (6535/6968/7199/9247).
//   • «Стоп» — отдельный случай: g_tts_muted + ожидание g_tts_busy.
//   • strip_dialog_prefixes вызывается ТОЛЬКО в send_tts_single_chunk
//     (17.3), после clean_text_for_tts. В enqueue_tts_chunk (23.16.8.8)
//     его нет — иначе дублирование.
//   • sanitize_user_text удаляет «Имя:» в начале КАЖДОЙ строки user turn.
//   • Консоль видит сырой visible_token. TTS — нормализованный текст.
//   • ctx_llama под std::shared_mutex: читатели — shared_lock,
//     reset/rebuild — unique_lock.
//   • get_current_time_ms() возвращает double: при uptime > ~4.6 ч float
//     теряет миллисекунды, что критично для auto-continue.
//   • Регенерация идёт через отдельный сэмплер smpl_regen (temp+0.5f),
//     чтобы ответ гарантированно отличался от предыдущего.
//   • Код не знает про пол и характер персоны. Личность — только
//     во внешнем --prompt-file. Плейсхолдеры {0}/{1}/{4} — только имена
//     и служебные символы.
//   • close_assistant_turn(llama_context*) НЕ берёт g_llama_rw_mutex —
//     вызывающий держит shared_lock или unique_lock. Это позволяет
//     вызывать из 23.17 (shared_lock), 23.14 (shared_lock),
//     23.16.5 (unique_lock уже взят).
// ============================================================================


// ============================================================================
// 1. ПОДКЛЮЧЕНИЕ БИБЛИОТЕК
// ============================================================================
// Назначение: системные заголовки, движки (Whisper, LLaMA), HTTP-клиент,
//   платформенные API.
// Инварианты: порядок включения не важен; console.cpp включается как .cpp —
//   это локальная реализация, без отдельной единицы трансляции.
// Используется: везде.

// --- 1.1. Системные C++ ---
#include <chrono>
#include <cstdio>
#include <cassert>
#include <fstream>
#include <regex>
#include <sstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#include <stdexcept>
#include <mutex>
#include <shared_mutex>
#include <atomic>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <locale>
#include <clocale>
#include <codecvt>
#include <queue>
#include <unordered_set>
#include <unordered_map>
#include <set>
#include <ctype.h>
#include <map>
#include <iterator>
#include <ctime>
#include <filesystem>
#include <random>
#include <condition_variable>
#include <cmath>
#include <deque>
#include <cstring>

// --- 1.2. Движки: Whisper + LLaMA ---
#include "common-sdl.h"
#include "common-whisper.h"
#include "whisper.h"
#include "llama.h"

// --- 1.3. Пользовательские модули ---
#include "console.h"
#include "console.cpp"

// --- 1.4. Сеть (XTTS, google-сервер) ---
#include <curl/curl.h>
#include "json.hpp"

// --- 1.5. Платформенные заголовки ---
#ifdef _WIN32
#include <Windows.h>
#include <fileapi.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif


// ============================================================================
// 2. ЦВЕТОВАЯ СХЕМА КОНСОЛИ
// ============================================================================
// Назначение: ANSI-коды для раскраски реплик, статусов, команд.
// Инварианты: C_USER / C_BOT — только цвет имени; статусы — серый/циан/красный.
// Используется: print_replica, print_bot_prefix, print_user_prompt,
//   append_status_to_current_line.

#define C_USER          "\033[32m"
#define C_BOT           "\033[1;33m"
#define C_RESET         "\033[0m"
#define C_STATUS_TTS    "\033[90m"
#define C_STATUS_CMD    "\033[36m"
#define C_STATUS_STOP   "\033[31m"
#define C_STATUS_SPEECH "\033[33m"  // (не используется; оставлен под будущие статусы речи)

#define C_TTS     C_STATUS_TTS
#define C_CMD     C_STATUS_CMD
#define C_STOP    C_STATUS_STOP


// ============================================================================
// 3. ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ И СИНХРОНИЗАЦИЯ
// ============================================================================
// Назначение: единое состояние приложения — бот, прерывания, TTS, ввод,
//   горячие клавиши, VAD, контекст LLaMA, сессия, флаги.
// Инварианты:
//   • Все флаги прерывания — std::atomic.
//   • g_ctx_llama_atomic защищён g_llama_rw_mutex (shared для чтения,
//     unique для reset/rebuild).
//   • g_saved_generation_mutex защищает g_saved_n_past / g_saved_embd_inp /
//     g_saved_was_interrupted / g_saved_timestamp.
//   • g_tts_queue_mutex защищает g_tts_queue; g_tts_queue_cv — для воркера.
//   • g_last_tts_mutex защищает g_last_tts_text. Порядок блокировок:
//     g_last_tts_mutex → g_tts_queue_mutex (в enqueue_tts). Обратный
//     порядок запрещён.
// Используется: везде.

// --- 3.1. Состояние бота ---
// IDLE — ждём ввода; GENERATING — генерируем ответ;
// INTERRUPTED — прерывание обрабатывается.
enum class BotState : uint8_t {
    IDLE = 0,
    GENERATING,
    INTERRUPTED
};
std::atomic<BotState> g_bot_state{ BotState::IDLE };

// --- 3.2. Причина прерывания ---
enum class InterruptReason : uint8_t {
    NONE = 0,
    VAD_SPEECH,     // barge-in: пользователь заговорил
    HOTKEY_STOP,    // Ctrl+Space, либо внутренняя синхронизация
    HOTKEY_ALT,     // Alt (push-to-talk) — не прерывание, но слот есть
    MANUAL_STOP     // команда «стоп»
};
std::atomic<InterruptReason> g_interrupt_reason{ InterruptReason::NONE };
std::atomic<bool> g_interrupt_processed{ false };
std::atomic<bool> g_shutting_down{ false };
std::atomic<bool> g_cancel_tts_requests{ false };

// --- 3.3. Жёсткий запрет XTTS ---
// true — TTS-воркер не отправляет запросы, семафор = 0.
std::atomic<bool> g_tts_muted{ false };

// --- 3.4. Занятость TTS-воркера ---
// true — воркер выполняет HTTP-запрос; используется для ожидания.
std::atomic<bool> g_tts_busy{ false };

// --- 3.5. Атомарный указатель на ctx_llama ---
// Читается под shared_lock, меняется под unique_lock (reset/rebuild).
std::atomic<llama_context*> g_ctx_llama_atomic{ nullptr };

// --- 3.6. Файл-семафор XTTS ---
// Временный файл, в который пишется 1/0. XTTS-сервер читает его, чтобы
// не проигрывать аудио, пока пользователь говорит (barge-in).
std::string g_xtts_control_file_path = "";
std::mutex g_xtts_control_mutex;
bool g_last_semaphore_value = true;
bool g_last_semaphore_initialized = false;

// --- 3.7. Ввод с клавиатуры ---
std::queue<std::string> input_queue;
std::mutex input_mutex;
std::atomic<bool> keyboard_input_running{ true };

// --- 3.8. Горячие клавиши ---
std::string g_hotkey_pressed = "";
std::mutex g_hotkey_pressed_mutex;
std::atomic<bool> g_shortcut_thread_running{ true };

// --- 3.9. Read-Write мьютекс для ctx_llama ---
std::shared_mutex g_llama_rw_mutex;

// --- 3.10. Последний текст, реально отправленный в TTS ---
// Собирается из того, что ушло в enqueue_tts. Инвариант И3: содержит
// текст ПОСЛЕДНЕГО TTS-сообщения. Накопление за ход — в enqueue_tts
// (update_last=true), замена — в командах (C4) и в repeat (C5).
// Очищается в начале хода (23.14, C1).
std::string g_last_tts_text = "";
std::mutex g_last_tts_mutex;

// --- 3.11. Verbose-режим ---
std::atomic<bool> g_verbose_mode{ false };

// --- 3.13. Мьютекс консольного вывода ---
// recursive: print_replica может вызываться из вложенных лямбд.
std::recursive_mutex g_console_mutex;

// --- 3.14. Буфер накопленного текста от Whisper ---
// Сегменты речи, ещё не отправленные в LLaMA.
std::string g_accumulated_text;
std::mutex g_text_accumulator_mutex;

// --- 3.15. Буфер отображаемого текста ---
// Последний распознанный сегмент — для отладки.
std::string g_display_text;
std::mutex g_display_mutex;

// --- 3.16. Мягкий лимит токенов ---
// При превышении — принудительная отправка накопленного текста в LLaMA.
std::atomic<int>  g_soft_limit_tokens{ 2560 };
std::atomic<bool> g_audio_thread_running{ false };

// --- 3.16.1. Активная речь пользователя (для guarded audio.clear) ---
// WHY: main-поток не знает локальное speech_active аудио-потока.
// Атомик позволяет 23.17 НЕ стирать кольцевой буфер, пока пользователь
// говорит — иначе начало следующей фразы срезается ("со второго слова").
// Пишет только аудио-поток, читает main — гонка исключена по построению.
std::atomic<bool> g_speech_active{ false };

// --- 3.17. Ожидающий запрос в LLaMA от аудио-потока ---
std::atomic<bool> g_pending_llm_request{ false };
std::string g_pending_llm_text;
std::mutex g_pending_llm_mutex;

// --- 3.18. Флаг принудительного сброса VAD ---
std::atomic<bool> g_force_vad_reset{ false };

// --- 3.19. Флаг сброса контекста ---
std::atomic<bool> g_reset_in_progress{ false };
std::mutex g_reset_mutex;
std::condition_variable g_reset_cv;

// --- 3.20. Whisper-промпт ---
// Bias для распознавания (имена участников). Не системный промпт.
std::string g_whisper_prompt = "";
std::mutex g_whisper_prompt_mutex;

// --- 3.21. Флаг «нужна пустая строка перед следующей парой» ---
static bool g_need_blank_before_next = false;

// --- 3.22. Флаг «приглашение пользователя уже напечатано» ---
static bool g_initial_prompt_printed = false;

// --- 3.22.1. Строка консоли (Windows), где стоит последнее приглашение ---
// Ряд (row), на котором напечатано стоящее приглашение «Друг: ». Нужен,
// чтобы дописать статус ([google], [regen], [repeat]…) РОВНО В КОНЕЦ
// реплики пользователя при клавиатурном вводе. readline после Enter может
// как перевести курсор на следующую строку (обычное эхо), так и оставить
// его в конце строки приглашения. Сохранённый ряд даёт точку
// присоединения статуса в ОБОИХ случаях — на новую строку статус
// никогда не попадает. POSIX не используется (там ANSI-переход вверх).
// Ставится ТОЛЬКО в print_user_prompt сразу после печати приглашения.
static int g_user_prompt_row = -1;

// --- 3.23. Состояние генерации для auto-continue ---
// double — чтобы при uptime > ~4.6 ч не терять миллисекунды.
int g_saved_n_past = 0;
std::vector<llama_token> g_saved_embd_inp;
double g_saved_timestamp = 0.0;
bool g_saved_was_interrupted = false;
std::mutex g_saved_generation_mutex;
std::atomic<bool> g_pending_continue_request{ false };

// --- 3.23.1. Флаг «следующий ход — regen» ---
// При regen откатываем embd_inp до user turn и восстанавливаем text_heard,
// но чтобы получить ДРУГОЙ ответ, первый токен берём из smpl_regen
// (temp = params.temp + 0.5f). Флаг сбрасывается в 23.16.8.2 после
// первого токена.
std::atomic<bool> g_regen_pending{ false };

// --- 3.24. Константы ---
const std::string DEFAULT_CHAT_SYMB = ": ";

// --- 3.25. Именованные константы ---
constexpr int    N_KEEP_MIN             = 512;   // минимум system-токенов при K-shift
constexpr int    N_KEEP_SLACK           = 64;    // запас над размером промпта
constexpr size_t MAX_PAST_PREV_SIZE     = 100;   // история n_past для regen/delete
constexpr int    MAX_EMPTY_ITERATIONS   = 5;     // сбоев decode подряд
constexpr int    INTERRUPT_CHECK_MS     = 50;    // опрос прерываний
constexpr int    DEFAULT_INTERRUPT_MS   = 100;   // порог barge-in по умолчанию
constexpr int    LOOP_CHECK_INTERVAL    = 5;     // каждые N токенов — loop-check
constexpr int    STOP_COMMAND_MAX_WORDS = 4;     // «стоп» не длиннее 4 слов
constexpr int    STOP_COMMAND_MAX_CHARS = 32;    // и 32 символов
constexpr int    K_SHIFT_DIVISOR        = 8;     // удаляем 1/8 хвоста при K-shift
constexpr int    MAX_SEGMENT_MS         = 30000; // потолок аудио-сегмента (И6)
constexpr int    AUDIO_CAPTURE_MARGIN_MS = 500;  // запас при capture_ms (И6)
constexpr int    AUDIO_BUFFER_MS        = 30000; // размер audio_async (И5)
// Максимальная длина пользовательского ввода с клавиатуры в символах.
// Защита от случайной вставки огромного текста. Голосовой ввод не
// обрезается этим лимитом — у него свой soft limit (3.16).
constexpr size_t MAX_USER_INPUT_CHARS   = 2000;
// Окно поиска стоп-строк / антипромптов. Должно быть ≥ максимальной
// длины stop_words / антипромпта. 1024 покрывает практические случаи.
constexpr size_t ANTIPROMPT_WINDOW      = 1024;

// --- 3.26. Структура TTS-запроса ---
// Один TtsRequest = один HTTP-запрос. Разбиение — до enqueue.
struct TtsRequest {
    std::string text;
    std::string voice;
    std::string language;
    std::string url;
    std::string stop_seq;
    std::string bot_sfx;
    std::string user_sfx;
    // WHY: поля bot_pfx/user_pfx удалены — их не читал никто
    // (send_tts_single_chunk принимал их как безымянные &&-параметры).
    // Префиксы ходов живут только в KV (антипромпты 22.30).
    std::string chat_symb;
    std::string person;
    std::string bot;
};
std::deque<TtsRequest> g_tts_queue;
std::mutex g_tts_queue_mutex;
std::condition_variable g_tts_queue_cv;
std::atomic<bool> g_tts_worker_running{ true };

// --- 3.27. Счётчик транскрипций ---
std::atomic<int> g_transcription_count{0};

// --- 3.28. Флаг «идёт обработка команды» ---
std::atomic<bool> g_command_in_progress{ false };

// --- 3.29. Заголовок консольного окна ---
static std::string g_last_console_title = "";
static std::mutex g_console_title_mutex;

// ============================================================================
// 4. ПРЕДВАРИТЕЛЬНЫЕ ОБЪЯВЛЕНИЯ
// ============================================================================
// Назначение: функции, определённые ниже, но используемые раньше.
// Инварианты: сигнатуры должны совпадать с определениями.
// Используется: в лямбдах и хелперах, объявленных до определений.

std::string getTempDir();
int utf8_length(const std::string& str);
std::string utf8_substr(const std::string& str, unsigned int start, unsigned int leng);
std::string normalize_template_token(const std::string& s);
std::string normalize_json_key(const std::string& key);

static void allow_xtts_file(std::string& path, int xtts_play_allowed);
static void print_replica(const std::string& color, const std::string& name,
                          const std::string& text, const std::string& status = "");
static void print_bot_prefix(const std::string& bot_name);
static void print_user_prompt(const std::string& person);


// ============================================================================
// 5. СТРОКОВЫЕ УТИЛИТЫ (UTF-8-aware)
// ============================================================================
// Назначение: trim, lowercase, подстроки, split, замена, детекторы границ
//   слов — всё с учётом UTF-8 (русские буквы — 2 байта).
// Инварианты: utf8_length/utf8_substr не режут многобайтные символы;
//   utf8_is_word_char считает кириллицу «словом», NBSP/тире — нет.
// Используется: везде, где есть текст.

namespace {

// --- 5.1. trim / ltrim / rtrim / trim_spaces_only ---
// trim удаляет все пробельные (включая \n, \r, \f, \v, 0xA0).
// trim_spaces_only — только ' ', '\t', 0xA0 (не трогает переводы строк).

inline void ltrim(std::string& s) {
    if (s.empty()) return;
    s.erase(s.begin(), std::find_if(s.begin(), s.end(),
        [](unsigned char ch) {
            return ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r'
                && ch != '\f' && ch != '\v' && ch != 0xA0;
        }));
}

inline void rtrim(std::string& s) {
    if (s.empty()) return;
    s.erase(std::find_if(s.rbegin(), s.rend(),
        [](unsigned char ch) {
            return ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r'
                && ch != '\f' && ch != '\v' && ch != 0xA0;
        }).base(), s.end());
}

inline void trim(std::string& s) {
    if (s.empty()) return;
    rtrim(s);
    ltrim(s);
}

inline void trim_spaces_only(std::string& s) {
    if (s.empty()) return;
    size_t end = s.size();
    while (end > 0) {
        unsigned char c = static_cast<unsigned char>(s[end - 1]);
        if (c == ' ' || c == '\t' || c == 0xA0) --end;
        else break;
    }
    s.resize(end);
    size_t start = 0;
    while (start < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[start]);
        if (c == ' ' || c == '\t' || c == 0xA0) ++start;
        else break;
    }
    if (start > 0) s.erase(0, start);
}

}  // namespace


// --- 5.2. Пунктуация ---
// IsPunctuationMark — ASCII-пунктуация (для ParseCommandAndGetKeyword).
// StripPunctuationMarks — удаляет все такие символы из строки.
bool IsPunctuationMark(char c) {
    switch (static_cast<unsigned char>(c)) {
        case ',': case '.': case '?': case '!':
        case ';': case ':': case '(': case ')':
        case '[': case ']': case '{': case '}':
        case '"': case '\'': case '`': case '~':
            return true;
        default: return false;
    }
}

std::string StripPunctuationMarks(const std::string& text) {
    std::string cleanText;
    cleanText.reserve(text.size());
    for (const auto& c : text) {
        if (!IsPunctuationMark(c)) cleanText += c;
    }
    return cleanText;
}


// --- 5.3. Lower-case (UTF-8-aware) ---
// Понимает кириллицу (U+0410..U+042F → U+0430..U+044F, U+0401 → U+0451).
// Остальные многобайтные символы копирует как есть.
std::string LowerCase(const std::string & text) {
    std::string result;
    result.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            result += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            ++i;
        }
        else if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
            unsigned char c2 = static_cast<unsigned char>(text[i + 1]);
            if (c == 0xD0 && c2 == 0x81) {
                // Ё → ё
                result += static_cast<char>(0xD1);
                result += static_cast<char>(0x91);
            }
            else if (c == 0xD0 && c2 >= 0x90 && c2 <= 0x9F) {
                // А..П → а..п
                result += static_cast<char>(0xD0);
                result += static_cast<char>(c2 + 0x20);
            }
            else if (c == 0xD0 && c2 >= 0xA0 && c2 <= 0xAF) {
                // Р..Я → р..я
                result += static_cast<char>(0xD1);
                result += static_cast<char>(c2 - 0x20);
            }
            else {
                result += text[i];
                result += text[i + 1];
            }
            i += 2;
        }
        else {
            size_t len = 1;
            if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            for (size_t j = 0; j < len && i + j < text.size(); ++j) {
                result += text[i + j];
            }
            i += len;
        }
    }
    return result;
}


// --- 5.4. Замена всех вхождений ---
// Защита от бесконечного цикла: если to содержит from — выходим после
// первой замены (иначе можно зациклиться).
std::string string_replace_all(std::string str, const std::string& from,
    const std::string& to) {
    if (from.empty()) return str;
    // WHY: при to == "" старый цикл удалял только ПЕРВОЕ вхождение
    // (to.find(from) для пустого to даёт 0 -> break после первой замены).
    // В 17.4 string_replace_all(text, "<|...|>", "") вызывается для
    // удаления спецтокенов — они оставались в тексте. Отдельная ветка
    // для пустого to удаляет ВСЕ вхождения.
    if (to.empty()) {
        size_t start_pos = 0;
        while ((start_pos = str.find(from, start_pos)) != std::string::npos) {
            str.erase(start_pos, from.length());
        }
        return str;
    }
    size_t start_pos = 0;
    while ((start_pos = str.find(from, start_pos)) != std::string::npos) {
        str.replace(start_pos, from.length(), to);
        start_pos += to.length();
        if (to.find(from) != std::string::npos) break;
    }
    return str;
}


// --- 5.5. Удаление завершающих UTF-8 символов ---
// Удаляет с конца inputString любые символы, входящие в targetCharacters
// (как множество UTF-8 символов). Кэш разбора targetCharacters — под mutex.
std::string RemoveTrailingCharactersUtf8(const std::string& inputString,
    const std::string& targetCharacters) {
    if (inputString.empty() || targetCharacters.empty()) return inputString;

    static std::mutex cache_mutex;
    static std::map<std::string, std::vector<std::string>> cache;

    std::vector<std::string> targets;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(targetCharacters);
        if (it == cache.end()) {
            std::vector<std::string> chars;
            size_t i = 0;
            const size_t n = targetCharacters.size();
            while (i < n) {
                unsigned char c = static_cast<unsigned char>(targetCharacters[i]);
                size_t step = 1;
                if (c < 0x80) step = 1;
                else if ((c & 0xE0) == 0xC0) step = 2;
                else if ((c & 0xF0) == 0xE0) step = 3;
                else if ((c & 0xF8) == 0xF0) step = 4;
                if (i + step > n) step = 1;
                chars.emplace_back(targetCharacters.substr(i, step));
                i += step;
            }
            cache[targetCharacters] = std::move(chars);
            it = cache.find(targetCharacters);
        }
        targets = it->second;
    }

    size_t pos = inputString.length();
    while (pos > 0) {
        size_t char_start = pos - 1;
        while (char_start > 0 &&
            (static_cast<unsigned char>(inputString[char_start]) & 0xC0) == 0x80) {
            char_start--;
        }
        std::string last_char = inputString.substr(char_start, pos - char_start);
        bool should_remove = false;
        for (const auto& t : targets) {
            if (last_char == t) { should_remove = true; break; }
        }
        if (!should_remove) break;
        pos = char_start;
    }
    return inputString.substr(0, pos);
}


// --- 5.6. Длина в UTF-8 символах ---
int utf8_length(const std::string& str) {
    if (str.empty()) return 0;
    size_t i = 0;
    int chars = 0;
    const size_t ix = str.size();
    while (i < ix) {
        unsigned char c = static_cast<unsigned char>(str[i]);
        if (c <= 0x7F) { ++i; }
        else if ((c & 0xE0) == 0xC0) { if (i + 1 >= ix) return chars; i += 2; }
        else if ((c & 0xF0) == 0xE0) { if (i + 2 >= ix) return chars; i += 3; }
        else if ((c & 0xF8) == 0xF0) { if (i + 3 >= ix) return chars; i += 4; }
        else { ++i; }
        ++chars;
    }
    return chars;
}


// --- 5.7. Подстрока по UTF-8 символам ---
// start/leng — в символах, не в байтах. Границы не режут многобайтные.
std::string utf8_substr(const std::string & str, unsigned int start,
    unsigned int leng) {
    if (leng == 0) return "";
    const size_t ix = str.size();
    size_t i = 0;
    unsigned int chars = 0;
    size_t min_byte_index = std::string::npos;
    size_t max_byte_index = std::string::npos;
    while (i < ix) {
        if (chars == start) min_byte_index = i;
        if (chars == start + leng) { max_byte_index = i; break; }
        unsigned char c = static_cast<unsigned char>(str[i]);
        size_t step = 1;
        if (c <= 0x7F) step = 1;
        else if ((c & 0xE0) == 0xC0) { step = 2; if (i + 1 >= ix) return ""; }
        else if ((c & 0xF0) == 0xE0) { step = 3; if (i + 2 >= ix) return ""; }
        else if ((c & 0xF8) == 0xF0) { step = 4; if (i + 3 >= ix) return ""; }
        else return "";
        i += step;
        ++chars;
    }
    if (max_byte_index == std::string::npos) max_byte_index = ix;
    if (min_byte_index == std::string::npos || max_byte_index > ix) return "";
    return str.substr(min_byte_index, max_byte_index - min_byte_index);
}


// --- 5.8. Разбиение на UTF-8 символы ---
// Каждый элемент вектора — один UTF-8 символ (1–4 байта).
static std::vector<std::string> utf8_split_chars(const std::string& s) {
    std::vector<std::string> result;
    result.reserve(s.size() / 2 + 1);
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t step = 1;
        if (c < 0x80) step = 1;
        else if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;
        if (i + step > n) step = 1;
        result.emplace_back(s.substr(i, step));
        i += step;
    }
    return result;
}


// --- 5.9. Первый/последний UTF-8 символ ---
static std::string utf8_last_char(const std::string& s) {
    if (s.empty()) return "";
    size_t pos = s.length();
    size_t char_start = pos - 1;
    while (char_start > 0 &&
        (static_cast<unsigned char>(s[char_start]) & 0xC0) == 0x80) {
        char_start--;
    }
    return s.substr(char_start, pos - char_start);
}

// --- 5.9.1. Извлечение полных символов из буфера байтов ---
// Назначение: байтовые токены приходят по одному байту. Накапливаем их
//   в буфер и извлекаем только полные символы. Неполный хвост остаётся
//   в буфере до прихода следующих байтов.
// Инварианты: не режет многобайтные символы. Невалидный лид-байт
//   пропускается (защита от мусора).
// Используется: 23.16.8.4 (основной цикл генерации).
static std::string extract_complete_utf8(std::string& buffer) {
    if (buffer.empty()) return "";
    size_t complete_end = 0;
    size_t i = 0;
    while (i < buffer.size()) {
        unsigned char c = static_cast<unsigned char>(buffer[i]);
        int len = 1;
        if ((c & 0x80) == 0)       len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else {
            // Невалидный лид-байт: продолжение не читаем, байт уходит
            // в вывод как есть (мусорный символ). complete_end двигаем,
            // чтобы буфер не завис на битом байте.
            i++;
            complete_end = i;
            continue;
        }
        if (i + static_cast<size_t>(len) > buffer.size()) {
            // Неполный символ — останавливаемся, ждём следующих байтов.
            break;
        }
        complete_end = i + static_cast<size_t>(len);
        i += static_cast<size_t>(len);
    }
    if (complete_end == 0) return "";
    std::string result = buffer.substr(0, complete_end);
    buffer = buffer.substr(complete_end);
    return result;
}

static std::string utf8_first_char(const std::string& s) {
    if (s.empty()) return "";
    unsigned char c = static_cast<unsigned char>(s[0]);
    size_t step = 1;
    if (c < 0x80) step = 1;
    else if ((c & 0xE0) == 0xC0) step = 2;
    else if ((c & 0xF0) == 0xE0) step = 3;
    else if ((c & 0xF8) == 0xF0) step = 4;
    if (step > s.size()) step = s.size();
    return s.substr(0, step);
}


// --- 5.10. «Словесный» ли символ ---
// Буквы/цифры — слово. NBSP, длинное/короткое тире — нет.
static bool utf8_is_word_char(const std::string& ch) {
    if (ch.empty()) return false;
    unsigned char c = static_cast<unsigned char>(ch[0]);
    if (c < 0x80) {
        return std::isalnum(c) != 0;
    }
    if (ch == "\xC2\xA0") return false;
    if (ch == "\xE2\x80\x94") return false;
    if (ch == "\xE2\x80\x93") return false;
    return true;
}


// --- 5.10.1. UTF-8-aware граница слова ---
// true — перед позицией pos стоит не-слово (или начало строки).
static bool is_utf8_word_boundary(const std::string& haystack, size_t pos) {
    if (pos == 0) return true;
    if (pos > haystack.size()) return true;

    size_t char_start = pos - 1;
    while (char_start > 0 &&
        (static_cast<unsigned char>(haystack[char_start]) & 0xC0) == 0x80) {
        char_start--;
    }
    std::string left_char = haystack.substr(char_start, pos - char_start);
    return !utf8_is_word_char(left_char);
}


// --- 5.11. Нормализация JSON-ключа и шаблонного токена ---
// normalize_json_key — trim пробелов.
// normalize_template_token — trim + склейка «<| token |>» в «<|token|>».
std::string normalize_json_key(const std::string& key) {
    std::string result = key;
    trim(result);
    return result;
}

std::string normalize_template_token(const std::string& s) {
if (s.empty()) return s;
std::string result = s;
// WHY: обрезаем только пробелы/табы, но НЕ \n/\r — суффиксы пресетов
// несут структурные переводы строк ("<|eot_id|>\n"); обычный trim()
// съедал бы их и ломал границы turn'ов.
size_t start = result.find_first_not_of(" \t");
if (start == std::string::npos) return "";
size_t end = result.find_last_not_of(" \t");
result = result.substr(start, end - start + 1);
// WHY: regex убран. Класс ([^|>]?) матчИТ максимум ОДИН символ между
// чертами, поэтому "<|start_header_id| >" (YandexSaigaChatML.json) не
// нормализовался вовсе, а немой catch скрывал ошибку. Токен не
// распознавался parse_special и уходил в модель текстом.
// Сканер идемпотентен: чистый пресет проходит байт-в-байт, поэтому
// Llama-3 / ChatML / Gemma / Mistral не затрагиваются.
std::string out;
out.reserve(result.size());
bool seen_pipe_tag = false;      // уже встречался тег вида <|...|>
bool newline_since_tag = false;  // после тега был структурный \n
size_t i = 0;
const size_t n = result.size();
while (i < n) {
    unsigned char c = static_cast<unsigned char>(result[i]);
    // --- Серия пробелов/табов ---
    if (c == ' ' || c == '\t') {
        size_t j = i;
        while (j < n && (result[j] == ' ' || result[j] == '\t')) ++j;
        // WHY: в Saiga-пресете между ролью и следующим заголовком
        // стоит пробел ("...>system <|end_header_id|>"). Внутри
        // header-конструкции это артефакт форматирования: модель
        // обучалась на непрерывной последовательности заголовков.
        // Гасим пробелы ТОЛЬКО перед следующим <| и только пока не
        // было перевода строки — иначе structural \n суффиксов цел.
        if (seen_pipe_tag && !newline_since_tag &&
            j + 1 < n && result[j] == '<' && result[j + 1] == '|') {
            i = j;
            continue;
        }
        out.append(result, i, j - i);
        i = j;
        continue;
    }
    // --- Структурный перевод строки: сохраняем как есть ---
    if (c == '\n' || c == '\r') {
        newline_since_tag = true;
        out += result[i];
        ++i;
        continue;
    }
    // --- Кандидат в тег: ищем '>' в окне 64 байта без \n ---
    if (c == '<') {
        size_t close = std::string::npos;
        bool has_pipe = false;
        for (size_t k = i + 1; k < n && (k - i) <= 64; ++k) {
            if (result[k] == '\n' || result[k] == '\r') break;
            if (result[k] == '|') has_pipe = true;
            if (result[k] == '>') { close = k; break; }
        }
        // WHY: нормализуем ТОЛЬКО pipe-теги (<|...|>). Gemma
        // (<start_of_turn>), Mistral ([INST]) и HTML не трогаем —
        // у них пробелы внутри могут быть значимыми.
        if (close != std::string::npos && has_pipe) {
            out += '<';
            for (size_t k = i + 1; k < close; ++k) {
                // Имя спецтокена не содержит пробелов: любой пробел
                // внутри — артефакт, из-за которого токен не находится
                // в словаре и И2 ломается молча.
                if (result[k] == ' ' || result[k] == '\t') continue;
                out += result[k];
            }
            out += '>';
            seen_pipe_tag = true;
            newline_since_tag = false;
            i = close + 1;
            continue;
        }
    }
    out += result[i];
    ++i;
}
return result = std::move(out);
}


// --- 5.12. Парсинг списка float ---
// «0.5,0.3,0.2» → vector<float>. Ошибка — пустой вектор.
std::vector<float> parse_float_list(const std::string& s) {
    std::vector<float> result;
    if (s.empty()) return result;
    std::stringstream ss(s);
    std::string item;
    try {
        while (std::getline(ss, item, ',')) {
            trim(item);
            if (!item.empty()) result.push_back(std::stof(item));
        }
    }
    catch (...) { result.clear(); }
    return result;
}


// --- 5.13. Тип KV-кэша из строки ---
static ggml_type parse_cache_type_str(const std::string& s) {
    std::string low = s;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    if (low == "f16"  || low == "fp16") return GGML_TYPE_F16;
    if (low == "f32"  || low == "fp32") return GGML_TYPE_F32;
    if (low == "q8_0")                  return GGML_TYPE_Q8_0;
    if (low == "q4_0")                  return GGML_TYPE_Q4_0;
    if (low == "q4_1")                  return GGML_TYPE_Q4_1;
    if (low == "q5_0")                  return GGML_TYPE_Q5_0;
    if (low == "q5_1")                  return GGML_TYPE_Q5_1;
    return GGML_TYPE_F16;
}


// --- 5.14. Монотонное время в секундах ---
// double, а не float: при uptime > ~4.6 ч float теряет миллисекунды.
// Для auto-continue (continue_max_ms до 10000) это критично.
double get_current_time_ms() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()
    ) / 1000.0;
}


// --- 5.15. Директория для временных файлов ---
// Сначала std::filesystem, затем платформенный fallback.
std::string getTempDir() {
    try {
        auto temp_path = std::filesystem::temp_directory_path();
        if (!temp_path.empty()) return temp_path.string();
    }
    catch (...) {}
#ifdef _WIN32
    TCHAR path_buf[MAX_PATH] = { 0 };
    DWORD ret_val = GetTempPath(MAX_PATH, path_buf);
    if (ret_val == 0 || ret_val > MAX_PATH) return "";
    if (path_buf[0] == 0) return "";
#if defined(UNICODE) || defined(_UNICODE)
    try {
        std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
        std::string result = converter.to_bytes(path_buf);
        if (!result.empty() && (result.back() == '\\' || result.back() == '/'))
            result.pop_back();
        return result;
    }
    catch (...) { return ""; }
#else
    std::string result(path_buf);
    if (!result.empty() && (result.back() == '\\' || result.back() == '/'))
        result.pop_back();
    return result;
#endif
#else
    const char* tmpdir = std::getenv("TMPDIR");
    if (tmpdir && tmpdir[0] != '\0') return std::string(tmpdir);
    return "/tmp";
#endif
}


// --- 5.16. Файл-семафор XTTS ---
// write_semaphore_instant — атомарная запись '1'/'0' с fsync/FlushFileBuffers.
// allow_xtts_file — публичная точка: кэширует последнее значение, чтобы
// не писать файл каждый тик audio-потока.
static void write_semaphore_instant(const std::string & filepath, bool allowed) {
    const char* value = allowed ? "1" : "0";
#ifdef _WIN32
    HANDLE hFile = CreateFileA(filepath.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
        NULL, CREATE_ALWAYS, FILE_FLAG_WRITE_THROUGH, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        DWORD bytesWritten;
        WriteFile(hFile, value, 1, &bytesWritten, NULL);
        FlushFileBuffers(hFile);
        CloseHandle(hFile);
    }
#else
    int fd = open(filepath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        write(fd, value, 1);
        fsync(fd);
        close(fd);
    }
#endif
}

static void allow_xtts_file(std::string & path, int xtts_play_allowed) {
    std::lock_guard<std::mutex> lock(g_xtts_control_mutex);

    if (g_xtts_control_file_path.empty()) {
        std::string temp_path = getTempDir();
        if (temp_path.empty()) return;
#if __cplusplus >= 201703L
        std::filesystem::path p(temp_path);
        g_xtts_control_file_path = (p / "xtts_play_allowed.txt").string();
#else
        g_xtts_control_file_path = temp_path;
        if (g_xtts_control_file_path.back() != '/' &&
            g_xtts_control_file_path.back() != '\\') {
            g_xtts_control_file_path += '/';
        }
        g_xtts_control_file_path += "xtts_play_allowed.txt";
#endif
    }

    path = g_xtts_control_file_path;

    bool new_value = (xtts_play_allowed == 1);
    if (g_last_semaphore_initialized && g_last_semaphore_value == new_value) {
        return;
    }
    g_last_semaphore_value = new_value;
    g_last_semaphore_initialized = true;

    write_semaphore_instant(g_xtts_control_file_path, new_value);

    if (g_verbose_mode.load()) {
        fprintf(stderr, "[Semaphore] Записано %d в %s\n",
            xtts_play_allowed, g_xtts_control_file_path.c_str());
    }
}


// --- 5.17. Токенизация ---
// llama_tokenize_ex — двухпроходная обёртка над llama_tokenize:
//   первый вызов может вернуть отрицательное число (сколько нужно),
//   второй — реальную длину.
// llama_token_to_piece — обёртка над llama_token_to_piece с ресайзом.
static std::vector<llama_token> llama_tokenize_ex(
    struct llama_context* ctx,
    const std::string& text,
    bool add_bos,
    bool parse_special) {
    if (!ctx) return {};
    const llama_model* model = llama_get_model(ctx);
    if (!model) return {};
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (!vocab) return {};
    int n_tokens = static_cast<int>(text.length()) + (add_bos ? 1 : 0);
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(),
        result.data(), result.size(), add_bos, parse_special);
    if (n_tokens == INT32_MIN) {
        fprintf(stderr, "Warning: tokenization overflow (INT32_MIN)\n");
        return {};
    }
    if (n_tokens < 0) {
        result.resize(static_cast<size_t>(-n_tokens));
        int check = llama_tokenize(vocab, text.data(), text.length(),
            result.data(), result.size(), add_bos, parse_special);
        if (check != -n_tokens) {
            fprintf(stderr, "Warning: token count mismatch after resize\n");
        }
        // WHY: n_tokens отрицателен (результат первого вызова), реальная
        // длина после второго вызова — check. resize(size_t(n_tokens))
        // при n_tokens < 0 давал гигантский размер и length_error.
        result.resize(static_cast<size_t>(check));
    }
    else {
        result.resize(static_cast<size_t>(n_tokens));
    }
    return result;
}

static std::string llama_token_to_piece(
const struct llama_context* ctx,
llama_token token) {
if (!ctx) return "";
const llama_model* model = llama_get_model(ctx);
if (!model) return "";
const llama_vocab* vocab = llama_model_get_vocab(model);
if (!vocab) return "";
std::vector<char> result(8);
// WHY: render=true вместо false. При render=false байтовые токены
// (китайские иероглифы, редкая кириллица — всё, что не входит в
// словарь токенизатора) выводятся как ТЕКСТ "<0xE6>". При render=true
// функция возвращает СЫРОЙ БАЙТ 0xE6, который при накоплении с
// последующими байтами образует полный символ. Специальные токены
// (<|eot_id|>, <think> и т.д.) не затрагиваются — они хранятся в
// словаре как целые токены и выводятся как текст при любом render.
const int n_tokens = llama_token_to_piece(vocab, token,
result.data(), result.size(), 0, true);
if (n_tokens < 0) {
result.resize(static_cast<size_t>(-n_tokens));
int check = llama_token_to_piece(vocab, token,
result.data(), result.size(), 0, true);
GGML_ASSERT(check == -n_tokens);
}
else {
result.resize(static_cast<size_t>(n_tokens));
}
return std::string(result.data(), result.size());
}


// --- 5.18. Санитизация пользовательского текста ---
// Назначение: превратить user turn в безопасный для модели текст.
// Удаляет:
//   • спецтокены <|...|> — чтобы модель не воспринимала их как
//     структурные маркеры диалога;
//   • начала строк "Имя: " — чтобы случайная вставка диалога
//     (например, "Адам: Привет\nЭмма: Как дела?") не воспринималась
//     моделью как готовая история и не продолжалась.
//
// Имена передаются из run() через глобалы: g_sanitize_person,
// g_sanitize_bot. Если пусты — только спецтокены.
// Инварианты: удаляем «Имя:» только в НАЧАЛЕ строки. «Привет, Адам:»
// остаётся как есть.
// Используется: 23.15 при формировании user turn.

static std::string g_sanitize_person;
static std::string g_sanitize_bot;

static std::string sanitize_user_text(const std::string& text) {
    std::string result = text;
    try {
        static const std::regex re_special_token(R"(<\|[^|]*\|>)", std::regex::ECMAScript);
        result = std::regex_replace(result, re_special_token, "");
    } catch (const std::regex_error&) {
        result = string_replace_all(result, "<|start_header_id|>", "");
        result = string_replace_all(result, "<|end_header_id|>", "");
        result = string_replace_all(result, "<|eot_id|>", "");
        result = string_replace_all(result, "<|eo_id|>", "");
    }

    // Удаляем начала строк вида "Имя: " (только в начале строки).
    if (!g_sanitize_person.empty() || !g_sanitize_bot.empty()) {
        std::string out;
        out.reserve(result.size());
        size_t i = 0;
        const size_t n = result.size();
        bool at_line_start = true;
        while (i < n) {
            if (at_line_start) {
                bool removed = false;
                for (const std::string* name : {&g_sanitize_person, &g_sanitize_bot}) {
                    if (name->empty()) continue;
                    // WHY: Whisper часто распознаёт "Адам, привет" (с запятой).
                    // Без этой ветки "Адам," остаётся в user turn, и модель
                    // воспринимает это как новый диалоговый turn — симптом
                    // "Адам, Адам". Удаляем и "Имя: ", и "Имя:", и "Имя, ",
                    // и "Имя," — только в начале строки.
                    std::string with_symb   = *name + ": ";
                    std::string with_colon  = *name + ":";
                    std::string with_comma  = *name + ", ";
                    std::string with_comma2 = *name + ",";
                    if (result.compare(i, with_symb.size(), with_symb) == 0) {
                        i += with_symb.size();
                        removed = true;
                        break;
                    }
                    if (result.compare(i, with_colon.size(), with_colon) == 0) {
                        i += with_colon.size();
                        removed = true;
                        break;
                    }
                    if (result.compare(i, with_comma.size(), with_comma) == 0) {
                        i += with_comma.size();
                        removed = true;
                        break;
                    }
                    if (result.compare(i, with_comma2.size(), with_comma2) == 0) {
                        i += with_comma2.size();
                        removed = true;
                        break;
                    }
                }
                if (removed) {
                    at_line_start = true;
                    continue;
                }
            }
            char c = result[i];
            out += c;
            i++;
            at_line_start = (c == '\n' || c == '\r');
        }
        result = std::move(out);
    }

    return result;
}


// ============================================================================
// 6. АУДИОУТИЛИТЫ (VAD)
// ============================================================================
// Назначение: энергетический VAD. Один проход по PCM-буферу: high-pass
//   фильтр + средняя энергия за последние last_ms.
//
// Возвращает:
//   0 — нет речи / речь продолжается;
//   1 — начало речи (энергия последних сэмплов > vad_start_thold);
//   2 — конец речи (энергия последних сэмплов < vad_thold * energy_all).
//
// Инварианты:
//   • vad_simple_int возвращает 0, если в буфере меньше last_ms — иначе
//     деление на n_samples_last даст мусор.
//   • high_pass_filter_local модифицирует буфер in-place (вызывающий
//     должен передавать копию, если оригинал нужен дальше).
// Используется:
//   • в audio_input_thread_func — сегментация речи.

static void high_pass_filter_local(std::vector<float> & data,
                                   float cutoff,
                                   float sample_rate) {
    constexpr float PI_F = 3.14159265358979323846f;
    const float rc    = 1.0f / (2.0f * PI_F * cutoff);
    const float dt    = 1.0f / sample_rate;
    const float alpha = dt / (rc + dt);

    float y = data[0];
    for (size_t i = 1; i < data.size(); i++) {
        y = alpha * (y + data[i] - data[i - 1]);
        data[i] = y;
    }
}

static int vad_simple_int(std::vector<float> & pcmf32,
                          int   sample_rate,
                          int   last_ms,
                          float vad_thold,
                          float freq_thold,
                          bool  verbose,
                          float vad_start_thold = 0.000270f) {
    const int n_samples      = static_cast<int>(pcmf32.size());
    const int n_samples_last = (sample_rate * last_ms) / 1000;

    if (n_samples_last >= n_samples) {
        return 0;
    }

    if (freq_thold > 0.0f) {
        high_pass_filter_local(pcmf32, freq_thold, sample_rate);
    }

    float energy_all  = 0.0f;
    float energy_last = 0.0f;

    for (int i = 0; i < n_samples; i++) {
        energy_all += fabsf(pcmf32[i]);
        if (i >= n_samples - n_samples_last) {
            energy_last += fabsf(pcmf32[i]);
        }
    }

    energy_all  /= n_samples;
    energy_last /= n_samples_last;

    if (verbose) {
        fprintf(stderr,
                "%s: energy_all: %f, energy_last: %f, vad_thold: %f, freq_thold: %f\n",
                __func__, energy_all, energy_last, vad_thold, freq_thold);
    }

    if (vad_start_thold && energy_last > vad_start_thold) {
        if (verbose) fprintf(stderr, "[speech started!]: energy_last > %f\n", vad_start_thold);
        return 1;
    }

    if (energy_last > vad_thold * energy_all) {
        return 0;
    }

    if (verbose) fprintf(stderr, "[speech end]: energy_last < %f\n", vad_thold * energy_all);
    return 2;
}


// --- 6.1. capture_ms_for_segment (И6) ---
// Назначение: вычислить, сколько миллисекунд аудио запросить из
//   audio_async для сегмента, начавшегося в speech_start_ms.
// Инварианты:
//   • Не меньше 0.
//   • Потолок MAX_SEGMENT_MS (30 с) — размер audio_async (И5).
//   • +AUDIO_CAPTURE_MARGIN_MS — запас, чтобы не обрезать последний слог.
//   • Возвращает min(elapsed + margin, MAX_SEGMENT_MS).
// Используется: 20.10 (аварийное сегментирование), 20.11 (обычный конец).
static int capture_ms_for_segment(double speech_start_ms, double current_time) {
    int elapsed = static_cast<int>((current_time - speech_start_ms) * 1000.0);
    if (elapsed < 0) elapsed = 0;
    int ms = elapsed + AUDIO_CAPTURE_MARGIN_MS;
    if (ms > MAX_SEGMENT_MS) ms = MAX_SEGMENT_MS;
    return ms;
}


// ============================================================================
// 7. ФИЛЬТР ЛОГОВ WHISPER
// ============================================================================
// Назначение: отсечь информационные сообщения Whisper, оставить только
//   ошибки.
// Инварианты: пропускаем только GGML_LOG_LEVEL_ERROR; null-text игнорируем.
// Используется: whisper_log_set(whisper_log_filtered, nullptr) в 22.6.

static void whisper_log_filtered(ggml_log_level level, const char* text, void* user_data) {
    (void)user_data;
    if (text == nullptr) return;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fprintf(stderr, "%s", text);
    }
}


// ============================================================================
// 8. ВСТРОЕННЫЕ ПРОМПТЫ
// ============================================================================
// Назначение: fallback-личность и Whisper-prompt.
//
// Инварианты:
//   • Код не знает про пол, характер, роль. Личность и стиль задаются
//     только внешним --prompt-file.
//   • Fallback используется, только если --prompt-file не задан или
//     не открылся. Он максимально нейтрален — «просто ассистент».
//   • Fallback содержит правило про дату/время — чтобы динамическая
//     справка (23.15) использовалась, а не угадывалась.
//   • Few-shot примеров диалога нет: формат «Имя: текст» задаётся
//     ChatML-пресетом, а стиль — файлом личности.
//   • Whisper-prompt — bias для распознавания имён, не системный промпт.
// Используется: 22.4 (fallback), 22.12 (whisper).

// --- 8.1. Fallback-личность (если --prompt-file не задан) ---
// Минимальный нейтральный ассистент. Никакого пола, характера, ролей.
// Правило про дату/время согласовано с prompt_talk_emma.txt.
static const std::string k_fallback_persona_ru =
    "{0} разговаривает с {1}. {1} отвечает по существу, "
    "без списков, без скобок и без служебных меток. "
    "Если вопрос касается времени или даты, используй системную справку, "
    "переданную вместе с репликой, не угадывай.";

static const std::string k_fallback_persona_en =
    "{0} is talking with {1}. {1} replies briefly and to the point, "
    "no lists, no brackets, no service labels. "
    "If the question is about time or date, use the system reference "
    "passed with the message, do not guess.";

// --- 8.2. Whisper-prompt (bias для распознавания, не системный промпт) ---
// WHY: prompt — soft-bias декодера Whisper, а не инструкция. Короткий
// "{0}, {1}." почти не влияет на распознавание. Добавляем типичные
// короткие реплики и команды диалога — именно они теряются чаще всего
// ("да", "ну", "стоп", "повтори"). Длина ~40 токенов безопасна:
// лимит prompt = whisper_n_text_ctx()/2 ≈ 224 токена.
static const std::string k_whisper_prompt_ru =
    "{0} и {1} разговаривают. Живой диалог, короткие реплики: "
    "да, нет, ага, ну, слушай, погоди, стоп, повтори, сброс, погугли.";
static const std::string k_whisper_prompt_en =
    "A conversation between {0} and {1}. Short casual replies: "
    "yes, no, yeah, well, listen, wait, stop, repeat, reset, search.";

// ============================================================================
// 9. СТРУКТУРА ПАРАМЕТРОВ
// ============================================================================
// Назначение: все настройки, которые приходят из argv или имеют дефолты.
// Инварианты: auto_* флаги отключаются, если пользователь задал
//   соответствующее значение явно (n_predict, batch_size, min_tokens,
//   n_keep). Пол/гендер в параметрах отсутствуют — это свойство персоны,
//   задаётся внешним промптом.
// Используется: парсер 10.2, run() и все хелперы.

struct whisper_params {
    // --- 9.1. Производительность ---
    int32_t n_threads = 18;
    int32_t n_gpu_layers = 30;
    bool use_gpu = true;
    bool flash_attn = false;
    bool flash_attn_disable = false;
    int main_gpu = 0;
    std::string split_mode = "none";
    std::vector<float> tensor_split;

    // --- 9.2. Аудиозахват ---
    // Фактический захват — capture_ms_for_segment: от speech_start_ms
    // с потолком MAX_SEGMENT_MS (И6). Фиксированной длины сегмента нет.
    int32_t capture_id = -1;

    // --- 9.3. Энергетический VAD ---
    float vad_thold = 0.50f;
    float vad_start_thold = 0.000120f;
    float vad_last_ms = 800.0f;
    float freq_thold = 90.0f;
    int32_t interrupt_ms = DEFAULT_INTERRUPT_MS;

    // --- 9.4. LLaMA ---
    int32_t ctx_size = 8096;
    int32_t batch_size = 64;
    int32_t n_predict = 512;
    int32_t min_tokens = 0;
    float temp = 0.60f;
    int32_t top_k = 40;
    float top_p = 0.88f;
    float min_p = 0.0f;
    float repeat_penalty = 1.10f;
    int repeat_last_n = 128;
    int n_keep = N_KEEP_MIN;
    bool auto_n_keep = true;
    bool allow_newline = true;
    bool seqrep = true;

    // --- 9.5. Автонастройка ---
    bool auto_n_predict   = true;
    bool auto_batch_size  = true;
    bool auto_min_tokens  = true;
    std::string cache_type_k = "";
    std::string cache_type_v = "";

    // --- 9.6. TTS ---
    std::string xtts_voice = "Эмма";
    std::string xtts_url = "http://localhost:8020/";
    int sleep_before_xtts = 400;
    int split_after = 0;

    // --- 9.7. Имена ---
    // Пол, характер, стиль — не здесь. Только имена, которые подставляются
    // в плейсхолдеры {0} и {1}. Всё остальное — во внешнем --prompt-file.
    std::string person = "Адам";
    std::string bot_name = "Эмма";
    std::string wake_cmd = "";
    // --- 9.7.1. Гендерная подсказка ---
    // Короткая строка-напоминание о поле персонажа, задаётся через
    // --gender-hint в BAT-файле. Добавляется в конец системного промпта
    // (22.22) — единственный якорь рода: защищён n_keep и НЕ копится
    // в KV. В user turn на каждом ходу НЕ вставляется (23.15) — иначе
    // модель воспроизводит повторяющийся паттерн и срывается на повторы.
    // Пример: --gender-hint "Ты женщина, говори о себе в женском роде."
    std::string gender_hint = "";

    // --- 9.8. Язык ---
    std::string language = "ru";
    bool translate = false;

    // --- 9.9. Модели ---
    std::string model_wsp = "";
    std::string model_llama = "";

    // --- 9.10. Флаги ---
    bool print_energy = false;
    bool verbose_prompt = false;
    bool verbose = false;
    bool push_to_talk = false;
    std::string google_url = "http://localhost:8003/";
    std::string prompt = "";
    std::string instruct_preset = "";
    std::string path_session = "";
    std::string stop_words = "";

    // --- 9.11. Автопродолжение ---
    bool auto_continue = true;
    int32_t continue_max_ms = 10000;

    // --- 9.12. Instruct-пресет ---
    std::map<std::string, std::string> instruct_preset_data = {
        {"system_prompt_prefix", ""},
        {"system_prompt_suffix", ""},
        {"user_message_prefix", ""},
        {"user_message_suffix", ""},
        {"bot_message_prefix", ""},
        {"bot_message_suffix", ""},
        {"stop_sequence", ""}
    };

};


// ============================================================================
// 10. ПАРСИНГ АРГУМЕНТОВ КОМАНДНОЙ СТРОКИ
// ============================================================================
// Назначение: разобрать argv в whisper_params, напечатать --help.
// Инварианты:
//   • Любой неизвестный аргумент → печать usage + return false.
//   • Ошибка stoi/stof → печать usage + return false.
//   • Пол/гендер не парсятся: это свойство персоны, задаётся промптом.
//   • Плейсхолдер {5} в usage не упоминается и в промпты не
//     подставляется; из вывода модели он вырезается (23.16.8.4).
// Используется: run() в самом начале (22.1).

// --- 10.1. Печать справки ---
void whisper_print_usage(int argc, char** argv, const whisper_params & params) {
    (void)argc;
    fprintf(stderr, "\nusage: %s [options]\n\n", argv[0]);
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h,       --help           show this help message and exit\n");
    fprintf(stderr, "  -t N,     --threads N      [%-7d] number of threads (CPU)\n", params.n_threads);
    fprintf(stderr, "  -c ID,    --capture ID     [%-7d] capture device ID\n", params.capture_id);
    fprintf(stderr, "  -ngl N,   --n-gpu-layers N [%-7d] number of layers to store in VRAM\n", params.n_gpu_layers);
    fprintf(stderr, "  -vth N,   --vad-thold N    [%-7.2f] energy vad threshold\n", params.vad_thold);
    fprintf(stderr, "  -vths N,  --vad-start-thold[%-7.6f] energy vad min level to start\n", params.vad_start_thold);
    fprintf(stderr, "  -vlm N,   --vad-last-ms N  [%-7.2f] energy vad min silence after speech\n", params.vad_last_ms);
    fprintf(stderr, "  -fth N,   --freq-thold N   [%-7.2f] high-pass frequency cutoff\n", params.freq_thold);
    fprintf(stderr, "  --interrupt-ms N           [%-7d] ms of sustained speech to trigger barge-in\n", params.interrupt_ms);
    fprintf(stderr, "  -p NAME,  --person NAME    [%-7s] person name (placeholder {0})\n", params.person.c_str());
    fprintf(stderr, "  -bn NAME, --bot-name NAME  [%-7s] bot name (placeholder {1})\n", params.bot_name.c_str());
    fprintf(stderr, "  -w CMD,   --wake-command   [%-7s] wake word (optional)\n", params.wake_cmd.c_str());
    fprintf(stderr, "  -l LANG,  --language LANG  [%-7s] spoken language\n", params.language.c_str());
    fprintf(stderr, "  -tr,      --translate                translate from source language to english\n");
    fprintf(stderr, "  -mw FILE, --model-whisper  [%-7s] whisper model file\n", params.model_wsp.c_str());
    fprintf(stderr, "  -ml FILE, --model-llama    [%-7s] llama model file\n", params.model_llama.c_str());
    fprintf(stderr, "  --ctx_size N               [%-7d] size of the prompt context\n", params.ctx_size);
    fprintf(stderr, "  -b N,     --batch-size N   [auto: ctx/8, 128..2048] logical batch size\n");
    fprintf(stderr, "  -n N,     --n_predict N    [auto: ctx/16, 256..1024] max tokens to predict\n");
    fprintf(stderr, "  --temp N                   [%-7.2f] temperature\n", params.temp);
    fprintf(stderr, "  --top_k N                  [%-7d] top_k\n", params.top_k);
    fprintf(stderr, "  --top_p N                  [%-7.2f] top_p\n", params.top_p);
    fprintf(stderr, "  --min_p N                  [%-7.2f] min_p\n", params.min_p);
    fprintf(stderr, "  --repeat_penalty N         [%-7.2f] repetition penalty\n", params.repeat_penalty);
    fprintf(stderr, "  --repeat_last_n N          [%-7d] window for repetition penalty\n", params.repeat_last_n);
    fprintf(stderr, "  --n_keep N                 [auto: max(512, prompt+64), <= ctx/2]\n");
    fprintf(stderr, "  --min-tokens N             [auto: max(20, ctx/256)] min new tokens\n");
    fprintf(stderr, "  --cache-type-k NAME        [default: f16] K cache type\n");
    fprintf(stderr, "  --cache-type-v NAME        [default: f16] V cache type\n");
    fprintf(stderr, "  --xtts-voice NAME          [%-7s] xtts voice without .wav\n", params.xtts_voice.c_str());
    fprintf(stderr, "  --xtts-url TEXT            [%-7s] xtts server URL\n", params.xtts_url.c_str());
    fprintf(stderr, "  --sleep-before-xtts N      [%-7d] sleep llama inference before xtts, ms\n", params.sleep_before_xtts);
    fprintf(stderr, "  --split-after N            [%-7d] chunk size for xtts, 0=off\n", params.split_after);
    fprintf(stderr, "  --google-url TEXT          [%-7s] google-serper server URL\n", params.google_url.c_str());
    fprintf(stderr, "  --stop-words TEXT          [%-7s] llama stop words separated by ;\n", params.stop_words.c_str());
    fprintf(stderr, "  --prompt-file FNAME                 file with custom prompt (optional, built-in fallback)\n");
    fprintf(stderr, "  --gender-hint TEXT                  gender reminder appended to system prompt\n");
    fprintf(stderr, "  --instruct-preset TEXT              instruct preset without .json\n");
    fprintf(stderr, "  --session FNAME                     file to cache model state (KV)\n");
    fprintf(stderr, "  --auto-continue                     enable auto-continue (default: on)\n");
    fprintf(stderr, "  --no-auto-continue                  disable auto-continue\n");
    fprintf(stderr, "  --continue-max-ms N                 max ms after barge-in\n");
    fprintf(stderr, "  --allow-newline                     allow newlines in llama output\n");
    fprintf(stderr, "  --seqrep                            enable sequence repetition penalty\n");
    fprintf(stderr, "  --verbose                           print speed, debug info and write log file\n");
    fprintf(stderr, "  --verbose-prompt                    print the full prompt at start\n");
    fprintf(stderr, "  --print-energy                      print energy levels for vad debug\n");
    fprintf(stderr, "  --push-to-talk                      hold Alt to speak (default: off)\n");
    fprintf(stderr, "  --no-flash-attn                     force-disable flash attention\n");
    fprintf(stderr, "\n");
}


// --- 10.2. Основной парсер ---
bool whisper_params_parse(int argc, char** argv, whisper_params& params) {
    params.tensor_split.clear();
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        try {
            if (arg == "-h" || arg == "--help") {
                whisper_print_usage(argc, argv, params);
                return false;
            }
            else if (arg == "-t" || arg == "--threads") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.n_threads = std::stoi(argv[++i]);
            }
            else if (arg == "-ngl" || arg == "--n-gpu-layers") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.n_gpu_layers = std::stoi(argv[++i]);
            }
            else if (arg == "-ng" || arg == "--no-gpu") { params.use_gpu = false; }
            else if (arg == "-fa" || arg == "--flash-attn") { params.flash_attn = true; }
            else if (arg == "--no-flash-attn") {
                params.flash_attn_disable = true;
                params.flash_attn = false;
            }
            else if (arg == "--main-gpu") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.main_gpu = std::stoi(argv[++i]);
            }
            else if (arg == "--split-mode") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.split_mode = argv[++i];
            }
            else if (arg == "--tensor-split") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                std::string tensor_split_str = argv[++i];
                if (tensor_split_str.empty()) { std::cerr << "Error: empty tensor-split list" << std::endl; return false; }
                params.tensor_split = parse_float_list(tensor_split_str);
                if (params.tensor_split.empty()) { std::cerr << "Error: failed to parse tensor-split list" << std::endl; return false; }
                float sum = 0.0f;
                for (float val : params.tensor_split) {
                    if (val < 0.0f || val > 1.0f) { std::cerr << "Error: tensor-split values must be between 0.0 and 1.0" << std::endl; return false; }
                    sum += val;
                }
                if (fabs(sum - 1.0f) > 0.001f) {
                    std::cerr << "Warning: tensor-split values sum to " << sum << " (expected ~1.0)" << std::endl;
                }
            }
            else if (arg == "-c" || arg == "--capture") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.capture_id = std::stoi(argv[++i]);
            }
            else if (arg == "-vth" || arg == "--vad-thold") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.vad_thold = std::stof(argv[++i]);
            }
            else if (arg == "-vths" || arg == "--vad-start-thold") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.vad_start_thold = std::stof(argv[++i]);
            }
            else if (arg == "-vlm" || arg == "--vad-last-ms") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.vad_last_ms = std::stof(argv[++i]);
            }
            else if (arg == "-fth" || arg == "--freq-thold") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.freq_thold = std::stof(argv[++i]);
            }
            else if (arg == "--interrupt-ms") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.interrupt_ms = std::stoi(argv[++i]);
            }
            else if (arg == "--ctx_size") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.ctx_size = std::stoi(argv[++i]);
            }
            else if (arg == "-b" || arg == "--batch-size") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.batch_size = std::stoi(argv[++i]);
                params.auto_batch_size = false;
            }
            else if (arg == "-n" || arg == "--n_predict") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.n_predict = std::stoi(argv[++i]);
                params.auto_n_predict = false;
            }
            else if (arg == "--temp") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.temp = std::stof(argv[++i]);
            }
            else if (arg == "--top_k") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.top_k = std::stoi(argv[++i]);
            }
            else if (arg == "--top_p") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.top_p = std::stof(argv[++i]);
            }
            else if (arg == "--min_p") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.min_p = std::stof(argv[++i]);
            }
            else if (arg == "--repeat_penalty") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.repeat_penalty = std::stof(argv[++i]);
            }
            else if (arg == "--repeat_last_n") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.repeat_last_n = std::stoi(argv[++i]);
            }
            else if (arg == "--n_keep") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.n_keep = std::stoi(argv[++i]);
                params.auto_n_keep = false;
            }
            else if (arg == "--min-tokens") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.min_tokens = std::stoi(argv[++i]);
                params.auto_min_tokens = false;
            }
            else if (arg == "--cache-type-k") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.cache_type_k = argv[++i];
            }
            else if (arg == "--cache-type-v") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.cache_type_v = argv[++i];
            }
            else if (arg == "--allow-newline") { params.allow_newline = true; }
            else if (arg == "--seqrep") { params.seqrep = true; }
            else if (arg == "--xtts-voice") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.xtts_voice = argv[++i];
            }
            else if (arg == "--xtts-url") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.xtts_url = argv[++i];
            }
            else if (arg == "--sleep-before-xtts") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.sleep_before_xtts = std::stoi(argv[++i]);
            }
            else if (arg == "--split-after") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.split_after = std::stoi(argv[++i]);
            }
            else if (arg == "-p" || arg == "--person") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.person = argv[++i];
            }
            else if (arg == "-bn" || arg == "--bot-name") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.bot_name = argv[++i];
            }
            else if (arg == "--gender-hint") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.gender_hint = argv[++i];
            }
            else if (arg == "-w" || arg == "--wake-command") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.wake_cmd = argv[++i];
            }
            else if (arg == "-l" || arg == "--language") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.language = argv[++i];
            }
            else if (arg == "-tr" || arg == "--translate") { params.translate = true; }
            else if (arg == "-mw" || arg == "--model-whisper") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.model_wsp = argv[++i];
            }
            else if (arg == "-ml" || arg == "--model-llama") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.model_llama = argv[++i];
            }
            else if (arg == "-pe" || arg == "--print-energy") { params.print_energy = true; }
            else if (arg == "-vp" || arg == "--verbose-prompt") { params.verbose_prompt = true; }
            else if (arg == "--verbose") { params.verbose = true; g_verbose_mode.store(true); }
            else if (arg == "--push-to-talk") { params.push_to_talk = true; }
            else if (arg == "--google-url") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.google_url = argv[++i];
            }
            else if (arg == "--stop-words") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.stop_words = argv[++i];
            }
            else if (arg == "--instruct-preset") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.instruct_preset = argv[++i];
            }
            else if (arg == "--auto-continue") { params.auto_continue = true; }
            else if (arg == "--no-auto-continue") { params.auto_continue = false; }
            else if (arg == "--continue-max-ms") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.continue_max_ms = std::stoi(argv[++i]);
            }
            else if (arg == "--prompt-file") {
                if (i + 1 >= argc) { whisper_print_usage(argc, argv, params); return false; }
                const char* prompt_path = argv[++i];
                std::ifstream file(prompt_path);
                if (!file.is_open()) {
                    std::cerr << "Warning: failed to open prompt file: "
                              << prompt_path
                              << ". Using built-in fallback prompt.\n";
                } else {
                    std::copy(std::istreambuf_iterator<char>(file),
                              std::istreambuf_iterator<char>(),
                              std::back_inserter(params.prompt));
                    if (!params.prompt.empty() && params.prompt.back() == '\n')
                        params.prompt.pop_back();
                }
            }
            else if (arg == "--session") {
                if (i + 1 >= argc) { std::cerr << "Error: missing value after " << arg << std::endl; return false; }
                params.path_session = argv[++i];
            }
            else {
                fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
                whisper_print_usage(argc, argv, params);
                return false;
            }
        }
        catch (const std::exception& e) {
            std::cerr << "Error parsing argument: " << e.what() << std::endl;
            whisper_print_usage(argc, argv, params);
            return false;
        }
    }
    // Нормализация google_url: URL собирется как google_url + "google?q=...".
    // Без хвостового слэша «http://localhost:8003» дал бы
    // «http://localhost:8003google?q=...» — поиск молча ломался.
    if (!params.google_url.empty() && params.google_url.back() != '/') {
        params.google_url += '/';
    }
    // WHY: явные значения из BAT не клампятся в 22.2 (там только
    // auto-режим). Отрицательный temp/top_k или нулевой batch_size —
    // прямой путь в сэмплер/декодер. vad-пороги намеренно не трогаем:
    // их шкалы разные, неверный кламп опаснее отсутствия.
    if (params.temp < 0.0f) params.temp = 0.0f;
    if (params.top_k < 1) params.top_k = 40;
    if (params.min_tokens < 0) params.min_tokens = 0;
    if (params.batch_size < 1) params.batch_size = 64;
    if (params.n_predict < 1) params.n_predict = 512;
    if (params.split_after < 0) params.split_after = 0;
    if (params.sleep_before_xtts < 0) params.sleep_before_xtts = 0;
    if (params.continue_max_ms < 0) params.continue_max_ms = 10000;
    if (params.interrupt_ms < 0) params.interrupt_ms = DEFAULT_INTERRUPT_MS;
    if (params.vad_last_ms < 0.0f) params.vad_last_ms = 800.0f;
    return true;
}


// ============================================================================
// 11. ГОЛОСОВЫЕ КОМАНДЫ (ДЕТЕКТОРЫ)
// ============================================================================
// Назначение: распознать команду в тексте, извлечь ключевое слово.
// Инварианты:
//   • is_stop_command — только короткие фразы (≤4 слов, ≤32 символов).
//   • looks_like_command — не отбрасывать короткие реплики, которые могут
//     быть командами.
//   • ParseCommandAndGetKeyword — для "google" убирает префикс
//     «погугли»/«гугл»/...; для "call" — приводит имя к именительному.
// Используется: 23.9 (стоп), 20.11 (audio), 23.13 (google).

// --- 11.1. Команда «стоп» ---
static bool is_stop_command(const std::string& text_lower) {
    if (text_lower.empty()) return false;
    if (text_lower.size() > STOP_COMMAND_MAX_CHARS) return false;
    std::string clean = text_lower;
    clean = string_replace_all(clean, ".", " ");
    clean = string_replace_all(clean, "!", " ");
    clean = string_replace_all(clean, "?", " ");
    clean = string_replace_all(clean, ",", " ");
    trim(clean);
    if (clean.empty()) return false;
    int word_count = 1;
    for (size_t i = 1; i < clean.size(); ++i) {
        if (clean[i] == ' ' && clean[i - 1] != ' ') word_count++;
    }
    if (word_count > STOP_COMMAND_MAX_WORDS) return false;
    if (clean == "стоп" || clean == "stop" || clean == "хватит" ||
        clean == "тихо" || clean == "стой" || clean == "остановись" ||
        clean == "прекрати" || clean == "замолчи") return true;
    // WHY: чистим то, что Whisper вставляет вокруг «стоп»: дефис
    // («стоп-стоп»), кавычки, NBSP и тире. Раньше это ломало точное
    // сравнение и префиксное правило.
    clean = string_replace_all(clean, "-", " ");
    clean = string_replace_all(clean, "\"", " ");
    clean = string_replace_all(clean, "\xC2\xA0", " ");      // NBSP
    clean = string_replace_all(clean, "\xE2\x80\x94", " "); // —
    clean = string_replace_all(clean, "\xE2\x80\x93", " "); // –
    trim(clean);
    if (clean.empty()) return false;
    // WHY: префиксная проверка ловила «стоп» только в НАЧАЛЕ фразы:
    // «Эмма, стоп» / «ну стоп» не распознавались, TTS не глушился.
    // Ищем «стоп»/«stop» отдельным словом в любом месте короткой фразы
    // (лимиты ≤4 слов / ≤32 символа выше). Границы слова UTF-8 не дают
    // сработать «стопка книг» / «stopper».
    const char* stop_words_local[] = { "стоп", "stop" };
    for (const char* w : stop_words_local) {
        const size_t wlen = std::strlen(w);
        size_t p = 0;
        while ((p = clean.find(w, p)) != std::string::npos) {
            const size_t end_p = p + wlen;
            bool left_ok = is_utf8_word_boundary(clean, p);
            bool right_ok = (end_p == clean.size() ||
                             clean[end_p] == ' ' || clean[end_p] == '\t');
            if (left_ok && right_ok) return true;
            p = end_p;
        }
    }
    return false;
}


// --- 11.2. Похоже ли на команду ---
// Используется в audio-потоке, чтобы не отбрасывать короткие реплики,
// которые могут быть командами («стоп», «сброс»).
static bool looks_like_command(const std::string& text_lower) {
    if (text_lower.empty()) return false;
    static const std::vector<std::string> needles = {
        "стоп", "stop", "хватит", "тихо", "стой", "остановись",
        "прекрати", "замолчи",
        "сброс", "сбро", "обнул", "reset",
        "повтор", "repeat",
        "удали", "сотри", "убери", "delete",
        "перегенерир", "regenerate",
        "позови", "вызови", "call",
        "погугли", "загугли", "поищи", "найди",
        "зови", "верни", "дай", "смени",
        "включ", "выкл", "выключ",
        "гугл", "угли", "search", "find"
    };
    for (const auto& n : needles) {
        if (text_lower.find(n) != std::string::npos) return true;
    }
    return false;
}


// --- 11.3. Извлечение ключевого слова из команды ---
// Для "google": удаляет вводные («пожалуйста», «погугли», «гугл»...)
// и возвращает остаток.
// Для "call": приводит имя к именительному падежу (для русского).
std::string ParseCommandAndGetKeyword(std::string textHeardTrimmed,
    const std::string& command = "google") {
    textHeardTrimmed = StripPunctuationMarks(textHeardTrimmed);
    std::string sanitizedInput = textHeardTrimmed;
    size_t pos = 0;

    static const std::unordered_set<std::string> please_needles = {
        "can you hear me", "Can you hear me", "Are you here", "are you here",
        "Do you hear me", "do you hear me", "Пожалуйста", "пожалуйста",
        "Позови", "позови", "ты тут", "Ты тут", "ты здесь", "Ты здесь",
        "ты меня слышишь", "Ты меня слышишь", "ты слышишь меня",
        "Ты слышишь меня", "Hey", "hey", "please", "Please",
        "can you", "Can you", "let's", "Let's",
        "What do you think", "Что ты думаешь", "что ты думаешь",
        "Что ты об этом думаешь", "что ты об этом думаешь"
    };
    for (const auto& prefix : please_needles) {
        sanitizedInput = string_replace_all(sanitizedInput, prefix, "");
    }
    trim(sanitizedInput);

    if (command == "google") {
        // Единый список триггеров поиска — надмножество google_prefixes и
        // google_word_only из 23.12. Все needles в нижнем регистре:
        // sanitizedInput приходит сюда уже в LowerCase (23.11).
        // «угле» — кириллица; прежний «углe» содержал латинскую 'e' (U+0065)
        // и не совпадал никогда. Триггер ищется в ЛЮБОМ месте фразы
        // («Эмма, погугли курс евро»), а не только в начале.
        static const std::vector<std::string> trigger_words = [] {
            std::vector<std::string> v = {
                "погугли", "загугли", "нагугли", "гугли", "гугл",
                "угли", "угле", "гугле", "поищи", "поиск", "найди",
                "по гугли", "по гугле", "по угли",
                // Длинные фразы поверх коротких «поищи/найди»: сортировка
                // по длине ниже сама поставит их первыми, и из «поищи в
                // интернете новости» вырежется вся фраза, а не только
                // «поищи» (запрос без мусора «в интернете»).
                "поищи в интернете", "найди в интернете",
                "поищи в сети", "найди в сети", "поиск в интернете",
                "google", "search", "find"
            };
            // Длинные первыми: «по гугле» проверяется раньше «гугле»,
            // «погугли» раньше «угли».
            std::sort(v.begin(), v.end(),
                [](const std::string& a, const std::string& b) {
                    return a.size() > b.size();
                });
            return v;
        }();
        size_t trig_start = std::string::npos;
        size_t trig_end = std::string::npos;
        for (const auto& tw : trigger_words) {
            size_t p = 0;
            while ((p = sanitizedInput.find(tw, p)) != std::string::npos) {
                // Границы слова: «угли» внутри «погугли», «гугл» внутри
                // «гуглина» триггером не считаются.
                bool left_ok = is_utf8_word_boundary(sanitizedInput, p);
                size_t end_p = p + tw.size();
                bool right_ok = true;
                if (end_p < sanitizedInput.size()) {
                    right_ok = !utf8_is_word_char(
                        utf8_first_char(sanitizedInput.substr(end_p)));
                }
                if (left_ok && right_ok) {
                    trig_start = p;
                    trig_end = end_p;
                    break;
                }
                p = end_p;
            }
            if (trig_end != std::string::npos) break;
        }
        if (trig_end != std::string::npos) {
            std::string query = sanitizedInput.substr(trig_end);
            trim(query);
            if (!query.empty()) return query;
            // Триггер в конце («курс доллара, погугли») — берём всё до него.
            query = sanitizedInput.substr(0, trig_start);
            trim(query);
            return query;
        }
        // Триггер не найден — дальше сработает старый fallback find(command).
    }

    {
        size_t found = sanitizedInput.find(command);
        if (found != std::string::npos) {
            size_t base = found + command.size();
            while (base < sanitizedInput.size() &&
                (std::isspace(static_cast<unsigned char>(sanitizedInput[base])) ||
                 sanitizedInput[base] == ':')) { ++base; }
            pos = base;
        } else {
            // WHY: ветка find("Call") удалена — остаток старого call-режима:
            // вход всегда в нижнем регистре (23.11), вызов только с
            // command="google" — ветка была недостижима.
            pos = 0;
        }
    }

    // WHY: pos вычислен по sanitizedInput (после вырезания please-needles
    // длина изменилась); substr от исходной строки давал мусорный запрос
    // («пожалуйста погугли X» → хвост «льста погугли X»).
    return sanitizedInput.substr(pos);
}


// --- 11.4.0. Запрос, для которого цифры обязательны ---
// Курсы валют, крипта, погода, время: ответ сервера БЕЗ цифр и числительных
// — всегда мусор (заглушка или HTML-текст без тегов), бракуем целиком. Для всех
// остальных запросов («кто такой Пушкин», «что за фильм») цифры не
// обязательны: валидный текст без цифр браковать нельзя. Раньше
// глобальный цифровой фильтр в 11.4 убивал такой ответ, и Эмма говорила
// «получить не удалось», хотя сервер вернул данные. make_search_digest
// сам запрос не видит — признак «числового» запроса передаёт 23.13.
static bool search_query_wants_numbers(const std::string& query) {
    std::string ql = LowerCase(query);
    static const char* num_hints[] = {
        "курс", "доллар", "евро", "рубл", "юан", "тенге", "гривн",
        "биткоин", "bitcoin", "btc", "eth", "эфириум", "крипто",
        "погод", "температур", "сколько", "цена", "стоимост",
        "процент", "инфляц", "нефт", "золот"
    };
    for (const char* h : num_hints) {
        if (ql.find(h) != std::string::npos) return true;
    }
    return false;
}


// --- 11.4.0.1. Есть ли числовые данные в ответе (цифры ИЛИ числительные) ---
// Сервер мог вернуть числа СЛОВАМИ («плюс тринадцать градусов») — старый
// Open-Meteo-путь погоды переводил числа в слова для TTS. Проверка
// требовала только ЦИФРЫ: валидный ответ браковался целиком, и Эмма
// говорила «получить не удалось» — цифры «иногда пропадали» из ответа.
// Теперь словесные числительные и единицы тоже считаются данными.
static bool text_has_numeric_data(const std::string& s) {
    if (s.find_first_of("0123456789") != std::string::npos) return true;
    static const char* num_words[] = {
        "минус", "плюс", "градус", "процент", "миллиметр",
        "ноль", "один", "два", "три", "четыре", "пять",
        "шесть", "семь", "восемь", "девять", "десять",
        "двадцать", "тридцать", "сорок", "пятьдесят",
        "шестьдесят", "семьдесят", "восемьдесят", "девяносто", "сто"
    };
    std::string sl = LowerCase(s);
    for (const char* w : num_words) {
        if (sl.find(w) != std::string::npos) return true;
    }
    return false;
}


// --- 11.4. Умная обработка ответа поискового сервера ---
// Назначение: превратить сырой ответ /google в компактную однострочную
//   справку для контекста Эммы. Модель про поисковый сервер не знает —
//   она видит только сами данные.
// Правила:
//   • пустой ответ или служебная фраза отказа → "" (в 23.15 превратится
//     в честное «получить не удалось»);
//   • переводы строк → "; " (новости приходят списком);
//   • схлопывание лишних пробелов, обрезка по границе слова с защитой
//     UTF-8 (старый substr(0,500) мог резать кириллицу посреди буквы).
static std::string make_search_digest(const std::string& raw,
                                      bool query_is_numeric) {
    std::string s = raw;
    trim(s);
    if (s.empty()) return "";

    // Детект отказа/заглушки сервера: данных нет — Эмма честно так и скажет.
    // WHY: маркеры проверяются ТОЛЬКО на коротком ответе (<=200 символов).
    // Заглушка сервера — короткий текст отказа. Подстрока «Не удалось»
    // внутри ДЛИННОГО валидного ответа (заголовок новости про валюту)
    // раньше убивала весь дайджест: Эмма говорила «получить не удалось»,
    // хотя сервер вернул данные.
    static const std::vector<std::string> fail_markers = {
        "Извините", "временно недоступн", "Пустой запрос", "Не удалось"
    };
    if (utf8_length(s) <= 200) {
        for (const auto& m : fail_markers) {
            if (s.find(m) != std::string::npos) return "";
        }
    }

    // Мусорный формат: HTML-страница ошибки. HTML означает, что вернулась
    // страница ошибки, а не данные — честный отказ, а не пересказ мусора
    // моделью.
    if (s.find("<html") != std::string::npos ||
        s.find("<HTML") != std::string::npos ||
        s.find("<!DOCTYPE") != std::string::npos ||
        s.find("<body") != std::string::npos) {
        return "";
    }
    // Цифровой фильтр — ТОЛЬКО для «числовых» запросов (курсы, погода,
    // время): там ответ без цифр всегда мусор. Для остальных запросов
    // ответ без цифр валиден; глобальный фильтр убивал его целиком, и
    // Эмма говорила «получить не удалось», хотя сервер вернул данные —
    // программа лгала модели о результате поиска.
    if (query_is_numeric && !text_has_numeric_data(s)) {
        return "";
    }

    // Переводы строк → "; ".
    s = string_replace_all(s, "\r\n", "; ");
    s = string_replace_all(s, "\n", "; ");
    s = string_replace_all(s, "\r", "; ");

    // URL вырезаем: ассистент голосовой, ссылки вслух не произносятся,
    // а в контексте они только съедают токены (websearch/wikipedia
    // возвращают по ссылке на каждый результат).
    try {
        static const std::regex re_url(R"( ?(https?://|www\.)\S+)",
                                       std::regex::ECMAScript);
        s = std::regex_replace(s, re_url, "");
    } catch (const std::regex_error&) {
        // regex недоступен — оставляем ссылки, это только оптимизация.
    }
    // Схлопываем "; ;" (список новостей даёт пустые строки:
    // «Главные новости:; ; • ...») и « ;» (хвост после вырезанного URL).
    while (s.find("; ;") != std::string::npos ||
           s.find(" ;") != std::string::npos) {
        s = string_replace_all(s, "; ;", "; ");
        s = string_replace_all(s, " ;", ";");
    }

    // Схлопываем повторяющиеся пробелы.
    std::string out;
    bool prev_space = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!prev_space) { out += ' '; prev_space = true; }
        } else {
            out += c;
            prev_space = false;
        }
    }
    trim(out);
    if (out.empty()) return "";

    // Спецтокены шаблона из данных сервера вырезаем: инъекция должна быть
    // чистым текстом, иначе модель примет их за разметку хода.
    static const std::regex re_special_token(R"(<\|[^|]*\|>)", std::regex::ECMAScript);
    try {
        out = std::regex_replace(out, re_special_token, "");
    } catch (const std::regex_error&) {
        out = string_replace_all(out, "<|eot_id|>", "");
        out = string_replace_all(out, "<|start_header_id|>", "");
        out = string_replace_all(out, "<|end_header_id|>", "");
    }
    trim(out);
    if (out.empty()) return "";

    // Ограничение длины: дайджест уходит ТОЛЬКО в контекст LLM (в TTS он
    // не попадает), окно 8096 токенов — 1600 знаков это ~600-800 токенов.
    // Раньше 800 знаков: в дайджест новостей влезало 5-6 заголовков и
    // пересказ был бедным. Теперь помещается 10-12 сюжетов с описаниями.
    const size_t MAX_SEARCH_CHARS = 1600;
    if (out.length() > MAX_SEARCH_CHARS) {
        size_t cut = out.find_last_of(' ', MAX_SEARCH_CHARS);
        if (cut == std::string::npos || cut < MAX_SEARCH_CHARS / 2) {
            cut = MAX_SEARCH_CHARS;
            // Не резать посреди UTF-8 символа.
            while (cut > 0 &&
                   (static_cast<unsigned char>(out[cut]) & 0xC0) == 0x80) {
                --cut;
            }
        }
        out = out.substr(0, cut);
        trim(out);
        // Честная неполнота: обрезанный список помечаем многоточием.
        // Раньше хвост пропадал молча — Эмма выдавала урезанный список
        // за полный («вот новости»), хотя последнего пункта не было.
        out += " …";
    }
    return out;
}


// --- 11.4.1. Дайджест новостей? ---
// Сервер помечает новости префиксом «Главные новости». Для таких
// дайджестов 23.15 даёт модели ДРУГУЮ инструкцию: живой пересказ своими
// словами, а не дословное зачитывание списка (см. 23.15).
static bool digest_is_news(const std::string& digest) {
    return digest.rfind("Главные новости", 0) == 0;
}


// ============================================================================
// 12. HTTP-КЛИЕНТ (curl)
// ============================================================================
// Назначение: URL-кодирование, GET-запрос, преобразование URL в речь.
// Инварианты:
//   • send_curl — только GET, таймауты 30/10 с.
//   • progress_callback отменяет запрос при g_cancel_tts_requests или
//     g_tts_muted.
// Используется: 23.13 (google), 17.3 (TTS).

// --- 12.1. URL-кодирование ---
std::string UrlEncode(const std::string& str) {
    CURL* curl = curl_easy_init();
    if (curl) {
        char* encodedUrl = curl_easy_escape(curl, str.c_str(),
            static_cast<int>(str.length()));
        std::string escapedUrl;
        if (encodedUrl) {
            escapedUrl.assign(encodedUrl);
            curl_free(encodedUrl);
        }
        curl_easy_cleanup(curl);
        return escapedUrl;
    }
    return {};
}


// --- 12.2. Callback записи HTTP-ответа ---
static size_t WriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t realsize = size * nmemb;
    if (userp) {
        ((std::string*)userp)->append(static_cast<char*>(contents), realsize);
    }
    return realsize;
}


// --- 12.3. Callback прогресса ---
// Возвращает 1, если запрос нужно отменить. Используется для
// прерывания долгих TTS-запросов.
static int progress_callback(void* /*clientp*/,
    curl_off_t /*dltotal*/, curl_off_t /*dlnow*/,
    curl_off_t /*ultotal*/, curl_off_t /*ulnow*/) {
    if (g_cancel_tts_requests.load()) return 1;
    if (g_tts_muted.load()) return 1;
    return 0;
}


// --- 12.4. Простой GET-запрос ---
std::string send_curl(std::string url) {
    CURL* curl;
    CURLcode res;
    std::string readBuffer;
    curl = curl_easy_init();
    if (curl) {
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &readBuffer);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
        // WHY: без NOSIGNAL curl при резолве использует сигналы (SIGALRM)
        // — в многопоточном процессе (TTS-воркер живёт параллельно) это
        // гонка и возможный крах. Требование libcurl для multi-thread.
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        res = curl_easy_perform(curl);

        long http_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);

        // WHY безусловный лог: send_curl используется только для поиска
        // (23.13). Без --verbose сервер мог лежать молча — пользователь
        // видел лишь «не нашла» без причины. Ошибки редки, спама не будет.
        if (res != CURLE_OK) {
            fprintf(stderr, "[cURL] Ошибка GET-запроса: %s\n",
                    curl_easy_strerror(res));
            readBuffer.clear();
        } else if (http_code != 200) {
            fprintf(stderr, "[cURL] HTTP %ld для %s\n", http_code, url.c_str());
            readBuffer.clear();
        }

        curl_easy_cleanup(curl);
    }
    return readBuffer;
}


// --- 12.5. URL → произносимый текст ---
// «https://example.com/path?x=1» → «example dot com slash path».
std::string url_to_speech(const std::string& url) {
    std::string result;
    std::string clean_url = url;
    clean_url = string_replace_all(clean_url, "https://", "");
    clean_url = string_replace_all(clean_url, "http://", "");
    clean_url = string_replace_all(clean_url, "www.", "");
    size_t qpos = clean_url.find('?');
    if (qpos != std::string::npos) clean_url = clean_url.substr(0, qpos);
    size_t hpos = clean_url.find('#');
    if (hpos != std::string::npos) clean_url = clean_url.substr(0, hpos);
    if (!clean_url.empty() && clean_url.back() == '/') clean_url.pop_back();
    std::vector<std::string> parts;
    std::string current;
    for (char c : clean_url) {
        if (c == '.' || c == '/' || c == '-' || c == ' ') {
            if (!current.empty()) { parts.push_back(current); current.clear(); }
            if (c == '.') parts.push_back("dot");
            else if (c == '/') parts.push_back("slash");
            else if (c == '-') parts.push_back("dash");
            else if (c == ' ') parts.push_back("underscore");
        } else { current += c; }
    }
    if (!current.empty()) parts.push_back(current);
    for (size_t i = 0; i < parts.size(); ++i) {
        if (!result.empty()) result += " ";
        result += parts[i];
    }
    return result;
}


// ============================================================================
// 13. INSTRUCT-ПРЕСЕТ (PresetDerived)
// ============================================================================
// Назначение: все стоп-строки, антипромпты и префиксы выводятся из 7 полей
//   JSON-пресета. Новый пресет добавляется без перекомпиляции.
// Инварианты:
//   • stop_strings = {stop_sequence, bot_suffix, user_suffix} —
//     проверяются при генерации токенов (23.16.8.3).
//   • antiprompts = stop_strings + {bot_prefix, user_prefix, stop_words} —
//     проверяются по хвосту text_to_speak (23.16.8.7).
//   • bot_suffix (<|eot_id|>) — декодируется в KV через
//     close_assistant_turn (E1, 22.35) при нормальном завершении
//     генерации, чтобы следующий ход видел закрытый assistant turn (И2).
// Используется: 22.14, 22.15, 22.23, 22.31, 23.13, 23.16.8, 23.17.

struct PresetDerived {
    std::string sys_prefix;
    std::string sys_suffix;
    std::string user_prefix;
    std::string user_suffix;
    std::string bot_prefix;
    std::string bot_suffix;
    std::string stop_sequence;

    std::vector<std::string> stop_strings;
    std::vector<std::string> antiprompts;
};


// --- 13.1. Сборка PresetDerived из JSON-данных ---
static PresetDerived build_preset_derived(
    const std::map<std::string, std::string>& data)
{
    PresetDerived d;

    auto get = [&](const std::string& k) -> std::string {
        auto it = data.find(k);
        return (it == data.end()) ? "" : it->second;
    };

    d.sys_prefix    = get("system_prompt_prefix");
    d.sys_suffix    = get("system_prompt_suffix");
    d.user_prefix   = get("user_message_prefix");
    d.user_suffix   = get("user_message_suffix");
    d.bot_prefix    = get("bot_message_prefix");
    d.bot_suffix    = get("bot_message_suffix");
    d.stop_sequence = get("stop_sequence");

    auto add_stop = [&](const std::string& s) {
        if (!s.empty() &&
            std::find(d.stop_strings.begin(), d.stop_strings.end(), s)
                == d.stop_strings.end()) {
            d.stop_strings.push_back(s);
        }
    };
    add_stop(d.stop_sequence);
    add_stop(d.bot_suffix);
    add_stop(d.user_suffix);

    d.antiprompts = d.stop_strings;
    auto add_ap = [&](const std::string& s) {
        if (!s.empty() &&
            std::find(d.antiprompts.begin(), d.antiprompts.end(), s)
                == d.antiprompts.end()) {
            d.antiprompts.push_back(s);
        }
    };
    add_ap(d.bot_prefix);
    add_ap(d.user_prefix);

    {
        auto it = data.find("stop_words");
        if (it != data.end() && !it->second.empty()) {
            const std::string& s = it->second;
            size_t start = 0;
            while (start <= s.size()) {
                size_t end = s.find(';', start);
                if (end == std::string::npos) end = s.size();
                std::string word = s.substr(start, end - start);
                trim(word);
                if (!word.empty()) add_ap(word);
                if (end == s.size()) break;
                start = end + 1;
            }
        }
    }

    return d;
}


// --- 13.2. Универсальная обработка BOS ---
// Назначение: гарантировать, что embd_inp начинается с BOS-токена,
//   если модель его требует.
// Инварианты: BOS добавляется только если его нет ни в sys_prefix,
//   ни в user_prefix, ни в bot_prefix.
// Используется: 22.23, 22.24 (rebuild), 23.13 (reset).
static void ensure_bos_in_prompt(
    std::vector<llama_token>& embd_inp,
    llama_context* ctx,
    const llama_vocab* vocab,
    bool add_bos_token,
    const PresetDerived& preset)
{
    if (!add_bos_token || !vocab || !ctx) return;

    const llama_token bos_token = llama_vocab_bos(vocab);
    if (bos_token < 0) return;

    const std::string* probes[] = {
        &preset.sys_prefix,
        &preset.user_prefix,
        &preset.bot_prefix,
    };
    for (const std::string* p : probes) {
        if (!p || p->empty()) continue;
        std::vector<llama_token> toks =
            llama_tokenize_ex(ctx, *p, /*add_special=*/false, /*parse_special=*/true);
        for (llama_token t : toks) {
            if (t == bos_token) return;
        }
    }

    if (embd_inp.empty() || embd_inp[0] != bos_token) {
        embd_inp.insert(embd_inp.begin(), bos_token);
    }
}

// ============================================================================
// 14. WHISPER-ТРАНСКРИПЦИЯ
// ============================================================================
// Назначение: обёртка над whisper_full. Внутренний VAD Whisper отключён —
//   сегментация делается энергетическим VAD (секция 6).
//
// Параметры whisper_full:
//   beam_size=1, best_of=1, temperature_inc=0, no_timestamps=true,
//   audio_ctx=0, max_tokens=128, no_speech_thold=0.4.
//
// Выходы:
//   prob            — средняя вероятность токенов (legacy, fallback)
//   no_speech_prob  — вероятность «нет речи» для первого сегмента
//                     (точнее для фильтра галлюцинаций)
//   t_ms            — время выполнения, мс
//
// Инварианты:
//   • carry_initial_prompt = true — prompt передаётся в следующий сегмент.
//   • prompt_tokens_vec живёт до конца whisper_full — не освобождать раньше.
//   • --language auto → wparams.language = nullptr (Whisper сам определит).
//   • max_tokens = 128 (B1): русская речь ~2-3 токена/с, 30-секундный
//     сегмент — до 90 токенов; 64 может обрезать. Whisper всё равно
//     остановится на eot, если текст короче.
// Используется: 20.9 (warmup), 20.10 (аварийное сегментирование), 20.11 (конец речи).

static std::string transcribe(
    whisper_context* ctx,
    const whisper_params& params,
    const std::vector<float>& pcmf32,
    const std::string& prompt_text,
    float& prob,
    float& no_speech_prob,
    int64_t& t_ms,
    bool translate = false) {
    prob = 0.0f;
    no_speech_prob = 0.0f;
    t_ms = 0;
    if (!ctx) {
        std::cerr << "Ошибка: контекст Whisper не инициализирован" << std::endl;
        return "";
    }
    if (pcmf32.empty()) {
        if (params.verbose) {
            std::cerr << "Ошибка: входные аудиоданные пусты" << std::endl;
        }
        return "";
    }

    const auto t_start = std::chrono::high_resolution_clock::now();

    whisper_full_params wparams = whisper_full_default_params(
        WHISPER_SAMPLING_GREEDY);

    wparams.vad = false;

    wparams.beam_search.beam_size = 1;
    wparams.greedy.best_of = 1;
    wparams.temperature_inc = 0.0f;

    std::vector<whisper_token> prompt_tokens_vec;
    if (!prompt_text.empty()) {
        prompt_tokens_vec.resize(prompt_text.size() + 1);
        int n_tokens = whisper_tokenize(ctx, prompt_text.c_str(),
            prompt_tokens_vec.data(),
            static_cast<int>(prompt_tokens_vec.size()));
        if (n_tokens > 0) {
            prompt_tokens_vec.resize(static_cast<size_t>(n_tokens));
            wparams.prompt_tokens = prompt_tokens_vec.data();
            wparams.prompt_n_tokens = static_cast<int>(prompt_tokens_vec.size());
            wparams.carry_initial_prompt = true;
        } else {
            wparams.prompt_tokens = nullptr;
            wparams.prompt_n_tokens = 0;
        }
    } else {
        wparams.prompt_tokens = nullptr;
        wparams.prompt_n_tokens = 0;
    }

    wparams.print_progress = false;
    wparams.print_special = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.no_timestamps = true;
    wparams.translate = translate;
    // WHY: no_context = true — каждая реплика распознаётся НЕЗАВИСИМО.
    // В диалоге фразы не связаны грамматически: past-контекст только вредит
    // (Whisper дописывает хвост прошлой реплики к новой, галлюцинирует).
    // Главное: мусорные сегменты и warmup больше НЕ отравляют prompt_past.
    // Старый комментарий был ошибочен: по whisper.h no_context отключает
    // ТОЛЬКО past transcription, а prompt_tokens (bias имён) — это initial
    // prompt, он применяется при каждом вызове независимо от no_context.
    wparams.no_context = true;
    wparams.single_segment = true;
    wparams.token_timestamps = false;
    // WHY: suppress_blank = false. При true Whisper подавлял начальные
    // пробелы/пустые токены, что резало начало коротких слов ("а", "ну",
    // "ох") — они начинались с пробела в BPE-токенах, и модель не
    // видела их вовсе. Для диалоговой системы честное распознавание
    // важнее борьбы с галлюцинациями (её делает is_hallucination).
    wparams.suppress_blank = false;
    wparams.suppress_nst = true;
    wparams.temperature = 0.2f;
    wparams.entropy_thold = 2.4f;
    wparams.logprob_thold = -1.0f;
    // WHY: no_speech_thold понижен с 0.4 до 0.3. При 0.4 Whisper
    // отбрасывал короткие тихие реплики ("а", "ну", "эх") как "нет речи".
    // 0.3 — баланс: галлюцины на тишине всё ещё фильтруются (их
    // no_speech_prob обычно > 0.7), но короткие слова проходят.
    wparams.no_speech_thold = 0.3f;
    // WHY: length_penalty = 0.0 вместо 0.5. При 0.5 Whisper штрафовал
    // короткие гипотезы и предпочитал длинные — короткие предлоги и
    // междометия ("а", "о", "ну") проигрывали более длинным галлюцинам.
    // 0.0 — честная длина: что услышал, то и вернул.
    wparams.length_penalty = 0.0f;
    wparams.max_len = 96;

    {
        int model_text_ctx = static_cast<int>(whisper_n_text_ctx(ctx));
        // B1: 128, а не 64. Русская речь ~2-3 токена/с, 30-секундный
        // сегмент — до 90 токенов. Whisper остановится на eot, если
        // текст короче.
        int mt = 128;
        if (mt > model_text_ctx) mt = model_text_ctx;
        wparams.max_tokens = mt;
    }
    wparams.audio_ctx = 0;

    // Whisper: пустая строка и "auto" означают автоматическое определение языка.
    wparams.language =
        (params.language.empty() || params.language == "auto")
            ? nullptr
            : params.language.c_str();
    wparams.n_threads = params.n_threads;

    if (whisper_full(ctx, wparams, pcmf32.data(),
        static_cast<int>(pcmf32.size())) != 0) {
        if (params.verbose) {
            std::cerr << "Ошибка: не удалось выполнить транскрипцию аудио"
                      << std::endl;
        }
        const auto t_end = std::chrono::high_resolution_clock::now();
        t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            t_end - t_start).count();
        return "";
    }

    int prob_n = 0;
    std::string result;
    const int n_segments = whisper_full_n_segments(ctx);
    for (int i = 0; i < n_segments; ++i) {
        const char* text = whisper_full_get_segment_text(ctx, i);
        if (text != nullptr) result += text;
        const int n_tokens = whisper_full_n_tokens(ctx, i);
        for (int j = 0; j < n_tokens; ++j) {
            const auto token = whisper_full_get_token_data(ctx, i, j);
            prob += token.p;
            ++prob_n;
        }
    }
    if (prob_n > 0) prob /= static_cast<float>(prob_n);
    else prob = 0.0f;

    if (n_segments > 0) {
        no_speech_prob = whisper_full_get_segment_no_speech_prob(ctx, 0);
    }

    const auto t_end = std::chrono::high_resolution_clock::now();
    auto duration = t_end - t_start;
    if (duration.count() < 0) {
        t_ms = 0;
    }
    else {
        t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
    }
    return result;
}


// ============================================================================
// 15. ДЕТЕКТОР ГАЛЛЮЦИНАЦИЙ WHISPER
// ============================================================================
// Назначение: отсеивать мусорные выходы Whisper — субтитры, музыку,
//   повторы. НЕ должен рубить короткие легитимные реплики («да», «нет»,
//   «привет»).
//
// Инварианты:
//   • is_short_valid_reply проверяется ДО is_hallucination — иначе
//     «да»/«нет»/«bye» будут отброшены как слишком короткие.
//   • no_speech_prob проверяется отдельно в audio_input_thread_func.
// Используется: 20.10, 20.11, 23.11.

    // --- 15.1. Легитимный короткий ответ ---
    // Whitelist коротких слов + проверка «1–3 буквы без пунктуации».
    static bool is_short_valid_reply(const std::string & text_lower) {
    // WHY: убраны пробелы в конце слов. Whisper часто распознаёт "да"
    // без пробела, и whitelist.count("да") не находил "да " (с пробелом).
    // Короткие слова отбрасывались как галлюцинации.
    static const std::unordered_set<std::string> whitelist = {
    "да", "нет", "неа", "ага", "угу", "ок", "окей", "okay",
    "привет", "хай", "здравствуй", "здрасьте", "пока",
    "спасибо", "ну", "эй", "эй!", "хм", "ммм", "давай",
    "хватит", "ладно", "хорошо", "ясно", "понятно",
    "yes", "no", "yeah", "nope", "yep", "ok", "okay", "hi",
    "hello", "hey", "bye", "thanks", "thank you", "sure",
    "stop", "go", "right", "wrong", "maybe",
    // WHY: добавлены междометия и короткие реакции
    "а", "о", "эх", "ух", "ох", "уж", "ого", "увы",
    "ну-ка", "ага-ага", "угу-угу", "да-да", "нет-нет",
    "слушай", "смотри", "так", "тоже", "уже", "вот",
    "аж", "блин", "жаль", "лад", "бывает",
    "вау", "фу", "бе",
    "uh", "oh", "wow", "hmm", "mhm", "ugh", "oops", "yikes", "aw"
    };
    if (whitelist.count(text_lower)) return true;

    int len = utf8_length(text_lower);
    if (len >= 1 && len <= 3) {
        bool only_letters = true;
        size_t i = 0;
        const size_t n = text_lower.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(text_lower[i]);
            if (c < 0x80) {
                if (!std::isalpha(c)) { only_letters = false; break; }
                i += 1;
            } else if ((c & 0xE0) == 0xC0) { i += 2; }
            else if ((c & 0xF0) == 0xE0) { i += 3; }
            else if ((c & 0xF8) == 0xF0) { i += 4; }
            else { only_letters = false; break; }
        }
        if (only_letters) return true;
    }
    return false;
}


// --- 15.2. Детектор галлюцинаций ---
// Три уровня проверки:
//   1) точное совпадение с известным мусором;
//   2) подстроки «Субтитры», «Спасибо за просмотр» и т.п.;
//   3) повторяющийся паттерн (≥4 раза) + слово-доминанта (≥50%).
//
// is_short_valid_reply проверяется раньше exact_matches: иначе «bye»
// в exact_matches отбросит легитимное английское «bye».
static bool is_hallucination(const std::string& text) {
    std::string text_lower = LowerCase(text);
    trim(text_lower);

    if (is_short_valid_reply(text_lower)) {
        return false;
    }

    static const std::unordered_set<std::string> exact_matches_lower = {
        "thank you", "thanks for watching", "thank you for watching",
        "please subscribe", "like and subscribe", "subscribe to my channel",
        "see you next time", "the end",
        "amara.org", "subtitles by the amara org community",
        "продолжение следует",
        "субтитры подогнал симон",
        "редактор субтитров а.семкин корректор а.егорова",
        "[музыка]",
        "sous-titres", "sottotitoli", "untertitel",
        "www.mooji.org", "ご視聴ありがとうございました", "자막 제공", "mbc 뉴스",
        " ", "  ", "!", ".", "...", "♪", "[blank_audio]",
    };

    if (exact_matches_lower.count(text_lower)) return true;
    // WHY: «thank you.», «see you next time!», «the end...» — хвостовая
    // пунктуация ломала точное сравнение, мусор доходил до LLaMA.
    {
        std::string clean_ap = text_lower;
        while (!clean_ap.empty() &&
               (clean_ap.back() == '.' || clean_ap.back() == '!' ||
                clean_ap.back() == '?' || clean_ap.back() == ',' ||
                clean_ap.back() == ';' || clean_ap.back() == ':' ||
                clean_ap.back() == '"' || clean_ap.back() == '\'')) {
            clean_ap.pop_back();
        }
        trim(clean_ap);
        if (!clean_ap.empty() && exact_matches_lower.count(clean_ap)) {
            return true;
        }
    }

    static const std::vector<std::string> substrings = {
        "Редактор субтитров", "Спасибо за внимание",
        "Продолжение следует", "Translated by",
        "Thanks for watching", "Thank you for watching",
        "Субтитры", "До новых встреч", "Спасибо за просмотр",
        "СПОКОЙНАЯ МУЗЫКА", "ЗВОНОК В ДВЕРЬ",
        "Мы с вами поздравляем вас с праздником!",
        "заставка", "интро", "аутро"
    };

    static const std::vector<std::string> substrings_lower = []{
        std::vector<std::string> v;
        for (const auto& s : substrings) {
            v.push_back(LowerCase(s));
        }
        return v;
    }();
    // WHY: подстроки "Субтитры", "Спасибо за просмотр" и т.п. — это
    // маркеры субтитров, а не легитимные фразы. Если пользователь сказал
    // "Субтитры включи" — это команда, а не галлюцинация. Проверяем
    // подстроку только если текст короткий (<= 40 символов) и НЕ содержит
    // типичных командных слов. Иначе — легитимная реплика.
    static const std::vector<std::string> command_guards = {
        "включ", "выключ", "покажи", "убери", "переключ",
        "turn on", "turn off", "enable", "disable", "show"
    };
    bool looks_like_command = false;
    for (const auto& g : command_guards) {
        if (text_lower.find(g) != std::string::npos) {
            looks_like_command = true;
            break;
        }
    }
    // WHY: субтитровые «залпы» («Субтитры добавил DimaTorzok. Спасибо
    // за просмотр, ставьте лайки и подписывайтесь!») длиннее 40 символов
    // и раньше не ловились НИ ОДНИМ маркером — именно они доезжали до
    // LLaMA. Маркеры высокой точности ищем при ЛЮБОЙ длине; «слабые»
    // слова («субтитры», «интро», «заставка») — как раньше, только
    // <= 40, чтобы не рубить легитимное «смотрел фильм с субтитрами».
    static const std::vector<std::string> markers_any_len_lower = {
        "спасибо за просмотр", "спасибо за внимание",
        "thanks for watching", "thank you for watching",
        "translated by", "продолжение следует", "до новых встреч",
        "подписывайтесь на канал", "не забудьте подписаться",
        "смотрите также", "ставьте лайки", "like and subscribe",
        "dimatorzok", "amara.org", "subtitles by"
    };
    if (!looks_like_command) {
        for (const auto& sub : markers_any_len_lower) {
            if (text_lower.find(sub) != std::string::npos) return true;
        }
    }
    if (!looks_like_command && utf8_length(text) <= 40) {
        for (const auto& sub : substrings_lower) {
            if (text_lower.find(sub) != std::string::npos) return true;
        }
    }

    {
        std::string clean = text;
        clean = string_replace_all(clean, ",", "");
        clean = string_replace_all(clean, ".", "");
        clean = string_replace_all(clean, "!", "");
        clean = string_replace_all(clean, "?", "");
        clean = string_replace_all(clean, " ", "");
        if (clean.length() > 10) {
            for (size_t len = 3; len <= 20 && len <= clean.length() / 2; ++len) {
                std::string pattern = clean.substr(0, len);
                size_t count = 0;
                size_t pos = 0;
                while ((pos = clean.find(pattern, pos)) != std::string::npos) {
                    count++;
                    pos += len;
                }
                if (count >= 4) return true;
                // WHY: цикловые галлюцинации повторяют ДЛИННУЮ фразу 2-3
                // раза («...поздравляем вас с праздником!» ×2) — раньше
                // порог 4 ловил только однословные циклы. Паттерн >= 8
                // символов (не междометие) при 2 повторах — мусор.
                if (len >= 8 && count >= 2) return true;
            }
        }
    }

    {
        std::string clean = text;
        clean = string_replace_all(clean, ",", " ");
        clean = string_replace_all(clean, ".", " ");
        clean = string_replace_all(clean, "!", " ");
        clean = string_replace_all(clean, "?", " ");
        std::istringstream iss(clean);
        std::string word;
        std::unordered_map<std::string, int> word_counts;
        int total_words = 0;
        while (iss >> word) {
            if (word.length() >= 2) {
                word_counts[word]++;
                total_words++;
            }
        }
        // WHY: «да, да»/«ага, ага» (2 слова, 100% доминанта) — легитимные
        // эмфатические подтверждения, а не цикловая галлюцинация.
        // Циклы Whisper почти всегда дают >= 4 повторов слова.
        if (total_words >= 4) {
            for (const auto& [w, c] : word_counts) {
                if (c >= total_words * 0.5) return true;
            }
        }
    }

    if (utf8_length(text) < 3) {
        return true;
    }

    if (text.length() > 3 && text.length() < 20) {
        bool all_same = true;
        for (size_t i = 1; i < text.length(); ++i) {
            if (text[i] != text[0]) { all_same = false; break; }
        }
        if (all_same && text.length() >= 3) return true;
    }

    return false;
}


// --- 15.3. Учёт транскрипции ---
// Просто счётчик для статистики. Не влияет на поток.
static void note_transcription(const std::string& text) {
if (text.empty()) return;
(void)text;
g_transcription_count.fetch_add(1);
}

// --- 15.4. Строгая дедупликация сегмента ---
// Назначение: отсечь повторную транскрипцию ТОГО ЖЕ аудио, не трогая
//   новые фразы, которые просто начинаются с похожего слова.
// Инварианты:
//   • Дубликат = новый сегмент ЦЕЛИКОМ является суффиксом хвоста
//     накопленного. Префиксное совпадение ("Эмма" → "Эмма, погода?")
//     дубликатом НЕ считается — это новая реплика, её терять нельзя.
//   • Хвост — 50 байт, выровненные по границе UTF-8.
// Используется: 20.10, 20.11.
static bool is_duplicate_segment(const std::string& accumulated,
                                 const std::string& seg) {
    if (accumulated.empty() || seg.empty()) return false;
    std::string tail = accumulated;
    if (tail.length() > 50) {
        size_t cut = tail.length() - 50;
        // WHY: 50 байт могут разрезать UTF-8 символ — сдвигаем границу
        // до ближайшего лид-байта, иначе сравнение даст ложный минус.
        while (cut < tail.length() &&
               (static_cast<unsigned char>(tail[cut]) & 0xC0) == 0x80) {
            cut++;
        }
        tail = tail.substr(cut);
    }
    // WHY: старая проверка "seg начинается с tail" выбрасывала ЦЕЛИКОМ
    // новую фразу, если она начиналась с хвостового слова ("да", "Эмма").
    // После И6 (захват от speech_start_ms) перекрытия аудио больше нет,
    // поэтому дубликат возможен только как полный повтор куска хвоста.
    if (seg.length() > tail.length()) return false;
    return tail.compare(tail.length() - seg.length(), seg.length(), seg) == 0;
}


// ============================================================================
// 16. ОЧИСТКА ТЕКСТА ДЛЯ TTS
// ============================================================================
// Назначение: превратить вывод модели в чистый текст для XTTS.
// ВАЖНО: консоль видит сырой visible_token. Нормализация — только на
//   пути в TTS, в send_tts_async.
//
// Правила:
//   [квадратные]  → "" (удаляются целиком, включая содержимое)
//   {фигурные}    → "" (удаляются полностью)
//   <|...|>       → "" (любые спецтокены)
//   markdown      → очищается
//   HTML-теги     → пробел
//   (круглые)     → не трогаем: сервер XTTS заменяет на ', '
//
// Инварианты:
//   • clean_text_for_tts вызывается ТОЛЬКО из send_tts_async.
//   • Если после очистки осталась пустая строка — не отправляем.
//   • Односимвольные и короткие числовые ответы НЕ дропаются:
//     ассистент должен уметь сказать «42».
//   • *курсив* не теряет содержимое: «*слово*» → «слово».
// Используется: 17.4 (send_tts_async).

// --- 16.1. Проверка: маркер списка? ---
// Возвращает длину маркера (для удаления) или 0.
// Распознаёт: "- ", "* ", "+ ", "1. ", "1) ", "1: ", "• ", "· ", кириллица + точка.
static size_t detect_list_marker(const std::string& line, size_t start) {
    if (start >= line.size()) return 0;
    size_t p = start;

    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
    if (p >= line.size()) return 0;

    size_t marker_end = p;
    unsigned char c0 = static_cast<unsigned char>(line[p]);

    if ((line[p] == '-' || line[p] == '*' || line[p] == '+') &&
        p + 1 < line.size() &&
        (line[p + 1] == ' ' || line[p + 1] == '\t')) {
        marker_end = p + 2;
        while (marker_end < line.size() &&
               (line[marker_end] == ' ' || line[marker_end] == '\t')) {
            marker_end++;
        }
        return marker_end;
    }

    if (p + 2 < line.size() &&
        static_cast<unsigned char>(line[p]) == 0xE2 &&
        static_cast<unsigned char>(line[p + 1]) == 0x80 &&
        static_cast<unsigned char>(line[p + 2]) == 0xA2) {
        marker_end = p + 3;
        while (marker_end < line.size() &&
               (line[marker_end] == ' ' || line[marker_end] == '\t')) {
            marker_end++;
        }
        return marker_end;
    }
    if (p + 1 < line.size() &&
        static_cast<unsigned char>(line[p]) == 0xC2 &&
        static_cast<unsigned char>(line[p + 1]) == 0xB7) {
        marker_end = p + 2;
        while (marker_end < line.size() &&
               (line[marker_end] == ' ' || line[marker_end] == '\t')) {
            marker_end++;
        }
        return marker_end;
    }

    if (std::isdigit(c0)) {
        size_t q = p;
        while (q < line.size() &&
               std::isdigit(static_cast<unsigned char>(line[q]))) q++;
        size_t n_digits = q - p;
        if (n_digits >= 1 && n_digits <= 2 &&
            q < line.size() &&
            (line[q] == '.' || line[q] == ')' || line[q] == ':')) {
            size_t r = q + 1;
            while (r < line.size() &&
                   (line[r] == ' ' || line[r] == '\t')) r++;
            if (r > q + 1) return r;
        }
    }

    if (c0 >= 0x80) {
        size_t char_len = 1;
        if ((c0 & 0xE0) == 0xC0) char_len = 2;
        else if ((c0 & 0xF0) == 0xE0) char_len = 3;
        else if ((c0 & 0xF8) == 0xF0) char_len = 4;
        if (p + char_len < line.size() &&
            (line[p + char_len] == '.' ||
             line[p + char_len] == ')' ||
             line[p + char_len] == ':')) {
            const char punct = line[p + char_len];
            const std::string letter = line.substr(p, char_len);
            // WHY: буквенный маркер списка — это ОДИН символ нижнего
            // регистра ("а) пункт", "б. пункт"). Заглавная одиночная
            // буква с точкой — это ИНИЦИАЛ ("А. С. Пушкин").
            // Без этой проверки strip_all_list_markers (вызывается
            // ДВАЖДЫ: в clean_text_for_tts и в send_tts_single_chunk)
            // съедал "А. ", затем "С. " — от автора оставалась фамилия.
            const bool is_upper_initial =
                (letter == "\xD0\x90" || letter == "\xD0\x91" ||
                 letter == "\xD0\x92" || letter == "\xD0\x93" ||
                 letter == "\xD0\x94" || letter == "\xD0\x95" ||
                 letter == "\xD0\x81" || letter == "\xD0\x96" ||
                 letter == "\xD0\x97" || letter == "\xD0\x98" ||
                 letter == "\xD0\x99" || letter == "\xD0\x9A" ||
                 letter == "\xD0\x9B" || letter == "\xD0\x9C" ||
                 letter == "\xD0\x9D" || letter == "\xD0\x9E" ||
                 letter == "\xD0\x9F" || letter == "\xD0\xA0" ||
                 letter == "\xD0\xA1" || letter == "\xD0\xA2" ||
                 letter == "\xD0\xA3" || letter == "\xD0\xA4" ||
                 letter == "\xD0\xA5" || letter == "\xD0\xA6" ||
                 letter == "\xD0\xA7" || letter == "\xD0\xA8" ||
                 letter == "\xD0\xA9" || letter == "\xD0\xAA" ||
                 letter == "\xD0\xAB" || letter == "\xD0\xAC" ||
                 letter == "\xD0\xAD" || letter == "\xD0\xAE" ||
                 letter == "\xD0\xAF" ||
                 (char_len == 1 && letter[0] >= 'A' && letter[0] <= 'Z'));
            if (is_upper_initial) return 0;
            // WHY: сокращения-исключения. "г. Москва" — это город,
            // а не пункт списка. Проверяем по префиксу строки, а не
            // по одной букве, чтобы не сломать настоящий маркер "г)".
            static const char* k_abbrev_prefixes[] = {
                "\xD0\xB3.",   // г.
                "\xD0\xB3\xD0\xB3.", // гг.
                "\xD1\x82.",   // т.
                "\xD0\xB4.",   // д.
                "\xD1\x81.",   // с.
                "\xD0\xBF.",   // п.
                "\xD1\x83\xD0\xBB.", // ул.
                "\xD1\x81\xD1\x82\xD1\x80.", // стр.
                "\xD0\xB8\xD0\xBC.", // им.
                "\xD0\xB4\xD1\x80.", // др.
                "\xD0\xBF\xD1\x80\xD0\xBE\xD1\x84.", // проф.
                "\xD0\xB0\xD0\xBA\xD0\xB0\xD0\xB4."  // акад.
            };
            if (punct == '.') {
                for (const char* ap : k_abbrev_prefixes) {
                    const size_t alen = std::strlen(ap);
                    if (line.compare(p, alen, ap) == 0) return 0;
                }
            }
            size_t r = p + char_len + 1;
            size_t spaces = 0;
            while (r < line.size() &&
                   (line[r] == ' ' || line[r] == '\t')) { r++; spaces++; }
            if (spaces > 0 || r >= line.size()) {
                // WHY: маркер списка обязан отделяться пробелом.
                // "а)пункт" без пробела — не маркер, а часть слова.
                if (spaces > 0) return r;
            }
        }
    }
    return 0;
}


// --- 16.2. Удаление маркеров списков в строках ---
static std::string strip_list_markers_lines(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    std::istringstream iss(text);
    std::string line;
    bool first_line = true;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();

        size_t marker_len = detect_list_marker(line, 0);
        if (marker_len > 0) {
            line = line.substr(marker_len);
        }

        if (!first_line) result += "\n";
        result += line;
        first_line = false;
    }
    return result;
}


// --- 16.3. Удаление маркеров внутри строки ---
// Осторожно: «1.5» — не маркер (после цифры идёт цифра, не пробел+буква).
static std::string strip_list_markers_inline(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);

        if (std::isdigit(c)) {
            size_t digit_start = i;
            size_t digit_end = i;
            while (digit_end < n &&
                   std::isdigit(static_cast<unsigned char>(text[digit_end]))) {
                digit_end++;
            }
            size_t n_digits = digit_end - digit_start;

            bool left_ok = (digit_start == 0);
            if (!left_ok) {
                size_t prev = digit_start;
                while (prev > 0 &&
                       (text[prev - 1] == ' ' || text[prev - 1] == '\t')) {
                    prev--;
                }
                if (prev == 0) {
                    left_ok = true;
                } else {
                    std::string left_char = utf8_last_char(text.substr(0, prev));
                    if (left_char == "?" || left_char == "!" ||
                        left_char == "." || left_char == "\n" ||
                        left_char == "\r" || left_char == ":") {
                        left_ok = true;
                    }
                }
            }

            bool middle_ok = false;
            if (digit_end < n) {
                unsigned char m = static_cast<unsigned char>(text[digit_end]);
                if (m == '.' || m == ')' || m == ':') middle_ok = true;
            }

            bool right_ok = false;
            size_t after_punct = digit_end + 1;
            if (middle_ok && after_punct < n) {
                size_t spaces = 0;
                size_t j = after_punct;
                while (j < n && (text[j] == ' ' || text[j] == '\t')) {
                    j++; spaces++;
                }
                if (spaces > 0 && j < n) {
                    unsigned char next = static_cast<unsigned char>(text[j]);
                    if (std::isalpha(next) || next >= 0xC0) {
                        right_ok = true;
                    }
                }
            }

            if (n_digits >= 1 && n_digits <= 2 && left_ok && middle_ok && right_ok) {
                result += ' ';
                i = after_punct;
                while (i < n && (text[i] == ' ' || text[i] == '\t')) i++;
                continue;
            }

            for (size_t k = digit_start; k < digit_end; ++k) result += text[k];
            i = digit_end;
            continue;
        }

        result += text[i];
        i++;
    }
    return result;
}


// --- 16.4. Полная очистка маркеров списков ---
static std::string strip_all_list_markers(const std::string& text) {
    std::string result = strip_list_markers_lines(text);
    result = strip_list_markers_inline(result);
    return result;
}


// --- 16.5. Вставка пробела после пунктуации перед заглавной ---
// «Привет.Мир» → «Привет. Мир». Не трогает «1.5» (после точки цифра).
static std::string insert_space_after_punct_before_capital(
    const std::string& text) {
    std::string result;
    result.reserve(text.size() + 16);

    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);

        bool is_punct = false;
        size_t punct_len = 1;

        if (c == '.' || c == ',' || c == '!' || c == '?' ||
            c == ';' || c == ':') {
            is_punct = true;
        }
        else if (c == 0xE2 && i + 2 < n &&
                 static_cast<unsigned char>(text[i + 1]) == 0x80 &&
                 (static_cast<unsigned char>(text[i + 2]) == 0x93 ||
                  static_cast<unsigned char>(text[i + 2]) == 0x94)) {
            is_punct = true;
            punct_len = 3;
        }

        for (size_t k = 0; k < punct_len && i + k < n; ++k) {
            result += text[i + k];
        }
        i += punct_len;

        if (!is_punct) continue;

        if (i < n && std::isdigit(static_cast<unsigned char>(text[i]))) {
            continue;
        }
        if (i < n && (text[i] == ' ' || text[i] == '\t')) {
            continue;
        }

        bool need_space = false;
        if (i < n) {
            unsigned char nc = static_cast<unsigned char>(text[i]);
            if (nc >= 'A' && nc <= 'Z') {
                need_space = true;
            }
            else if (nc >= '0' && nc <= '9') {
                need_space = true;
            }
            else if (nc == 0xD0 && i + 1 < n) {
                unsigned char nc2 = static_cast<unsigned char>(text[i + 1]);
                if ((nc2 >= 0x90 && nc2 <= 0xAF) || nc2 == 0x81) {
                    need_space = true;
                }
            }
        }
        if (need_space) result += ' ';
    }
    return result;
}


// --- 16.5.1. Пробел после закрывающей скобки/кавычки ---
// Назначение: guarantee-правило. "(Смеётся)Ну" -> "(Смеётся) Ну".
// WHY: XTTS v2 обучен на текстах, где слова разделены пробелом.
//   Склеенное ")Ну" токенизатор BPE разобьёт на нестандартные
//   подтокены, и модель произнесёт искажённый слог. Разделитель
//   здесь важнее, чем «красивость» — это safety, не нормализация.
// Инварианты: НЕ трогаем пробел перед скобкой и внутри скобок;
//   не вставляем пробел перед пунктуацией ("(Смеётся), Ну" — ок);
//   не отделяем тире и многоточие ("(Смеётся)..." остаётся как есть).
// ВАЖНО: определение стоит ДО clean_text_for_tts (16.6) — иначе
//   MSVC даёт C3861 (идентификатор не найден) и каскадный C2593.
static std::string ensure_space_after_closing_bracket(const std::string& text);

static std::string ensure_space_after_closing_bracket(const std::string& text) {
    std::string result;
    result.reserve(text.size() + 16);
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        // WHY: разбираем UTF-8 по лид-байту, чтобы не резать кириллицу
        // (2 байта) и эмодзи (4 байта) на середине символа.
        size_t step = 1;
        if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;
        // Clamp: битый хвост в конце строки не должен выйти за границу.
        if (i + step > n) step = n - i;

        // Закрывающие скобки — ASCII. Кавычка-ёлочка » — 2 байта (C2 BB).
        bool is_closing = (c == ')' || c == ']' || c == '}');
        if (!is_closing && step == 2 && c == 0xC2 &&
            static_cast<unsigned char>(text[i + 1]) == 0xBB) {
            is_closing = true;
        }

        // Копируем текущий символ целиком (все его байты).
        for (size_t k = 0; k < step; ++k) result += text[i + k];
        i += step;

        if (!is_closing || i >= n) continue;

        unsigned char nc = static_cast<unsigned char>(text[i]);

        // WHY: разделитель уже есть — второй пробел только породит
        // двойные пробелы, которые потом придётся схлопывать.
        // NBSP (C2 A0) тоже считаем пробелом.
        if (nc == ' ' || nc == '\t' || nc == '\n' ||
            nc == '\r' || nc == '\f' || nc == '\v') {
            continue;
        }
        if (nc == 0xC2 && i + 1 < n &&
            static_cast<unsigned char>(text[i + 1]) == 0xA0) {
            continue;
        }

        // WHY: перед пунктуацией пробел не нужен — ")!" и ")," корректны.
        // Дефис и слэш тоже не отделяем: "(а)-б", "(а)/б".
        if (nc == '.' || nc == ',' || nc == '!' || nc == '?' ||
            nc == ';' || nc == ':' || nc == ')' || nc == ']' ||
            nc == '}' || nc == '"' || nc == '\'' ||
            nc == '-' || nc == '/') {
            continue;
        }

        // WHY: длинное/короткое тире (E2 80 94 / E2 80 93), многоточие
        // (E2 80 A6) и закрывающие кавычки (E2 80 9D / 9F / BA) — это
        // знаки препинания, а не начало слова. Пробел перед ними
        // ломает интонационную паузу, которую сервер считает по '—' и '…'.
        if (nc == 0xE2 && i + 2 < n &&
            static_cast<unsigned char>(text[i + 1]) == 0x80) {
            unsigned char nc3 = static_cast<unsigned char>(text[i + 2]);
            if (nc3 == 0x93 || nc3 == 0x94 || nc3 == 0xA6 ||
                nc3 == 0x9D || nc3 == 0x9F || nc3 == 0xBA) {
                continue;
            }
        }
        // Закрывающая ёлочка » (C2 BB) — тоже не начало слова.
        if (nc == 0xC2 && i + 1 < n &&
            static_cast<unsigned char>(text[i + 1]) == 0xBB) {
            continue;
        }

        // WHY: всё, что осталось, — начало слова: латиница, цифры и
        // любой UTF-8 лид-байт (>= 0xC0): кириллица D0/D1, открывающая
        // ёлочка « (C2 AB), эмодзи F0. Ставим разделитель.
        const bool next_is_word =
            (nc >= 'A' && nc <= 'Z') || (nc >= 'a' && nc <= 'z') ||
            (nc >= '0' && nc <= '9') || (nc >= 0xC0);
        if (next_is_word) result += ' ';
    }
    return result;
}

// --- 16.5.2. Нормализация пробелов вокруг пунктуации (без std::regex) ---
// Назначение: заменить четыре regex-правила из 16.6 однопроходным сканером.
// WHY: парсер <regex> в MSVC бросает error_paren на классе [\(\[] —
//   экранированная '[' внутри класса ломает подсчёт скобок группы.
//   Так как static const std::regex при исключении в конструкторе НЕ
//   считается инициализированным, попытка повторяется при КАЖДОМ вызове
//   clean_text_for_tts: в логе это непрерывный поток "fallback (spaces)",
//   а сама нормализация не выполнялась никогда.
// Правила (полный эквивалент удалённых regex):
//   «Привет  мир»  → «Привет мир»
//   «Привет , мир» → «Привет, мир»
//   «( Привет)»    → «(Привет)»
//   «Привет )»     → «Привет)»
// Инварианты: многобайтные символы копируются ЦЕЛИКОМ по лид-байту;
//   NBSP (C2 A0) пробелом не считается (его нормализует 17.3);
//   переводы строк не трогаем — они несут структуру реплики.
// Используется: 16.6 (clean_text_for_tts).
static std::string normalize_spaces_around_punct(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        // --- Серия пробелов/табов ---
        if (c == ' ' || c == '\t') {
            size_t j = i;
            while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
            // Хвостовые пробелы отбрасываем: разделителя после них нет,
            // trim_spaces_only всё равно срежет их ниже по 16.6.
            if (j >= n) { i = j; continue; }
            const unsigned char next = static_cast<unsigned char>(text[j]);
            // WHY: перед знаком препинания пауза не нужна — XTTS считает
            // интонационный шов по самому знаку, а пробел перед ним даёт
            // рваную просодию («мир ,» звучит как «мир… запятая»).
            const bool next_is_punct =
                (next == ',' || next == '.' || next == '!' ||
                 next == '?' || next == ';' || next == ':');
            const bool next_is_close =
                (next == ')' || next == ']' || next == '}');
            if (next_is_punct || next_is_close) { i = j; continue; }
            // Обычная серия между словами → ровно один пробел.
            out += ' ';
            i = j;
            continue;
        }
        // --- Открывающая скобка: съедаем пробелы сразу после неё ---
        if (c == '(' || c == '[') {
            out += static_cast<char>(c);
            ++i;
            while (i < n && (text[i] == ' ' || text[i] == '\t')) ++i;
            continue;
        }
        // --- Обычный символ: копируем целиком по длине UTF-8 ---
        size_t step = 1;
        if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;
        // Clamp: битый хвост в конце строки не должен выйти за границу.
        if (i + step > n) step = n - i;
        out.append(text, i, step);
        i += step;
    }
    return out;
}
// --- 16.6. Базовая очистка ---
// Вызывается ТОЛЬКО из send_tts_async.
static std::string clean_text_for_tts(const std::string& text) {
    std::string result = text;

    {
        std::string stripped = text;
        trim_spaces_only(stripped);
        while (!stripped.empty() &&
               (stripped.front() == '\n' || stripped.front() == '\r')) {
            stripped.erase(0, 1);
        }
        trim_spaces_only(stripped);
        while (!stripped.empty() &&
               (stripped.back() == '.' || stripped.back() == ')' ||
                stripped.back() == ':' || stripped.back() == '-' ||
                stripped.back() == '*' || stripped.back() == '+' ||
                stripped.back() == '\n' || stripped.back() == '\r')) {
            stripped.pop_back();
        }
        trim_spaces_only(stripped);
        // WHY: строка, опустевшая после срезки хвостовых знаков ('-',
        // '+', ')', '.'), — не речь. Решение раньше принималось по копии
        // 'stripped', но не применялось: одиночный '-' проходил весь
        // пайплайн (ни один этап не удаляет ASCII-дефис) и уходил в
        // HTTP-JSON XTTS. «42», «Я» не задеты — они не опустевают.
        if (stripped.empty()) {
            return "";
        }
        // Дропаем только настоящие артефакты (пустая строка, одиночный
        // знак, многоточие). Односимвольные и короткие числовые ответы
        // («42», «Я») — легитимные, их НЕ дропаем.
        if (!stripped.empty()) {
            bool all_punct = true;
            for (char c : stripped) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (!(uc == '.' || uc == ',' || uc == '!' || uc == '?' ||
                      uc == ';' || uc == ':')) {
                    all_punct = false;
                    break;
                }
            }
            if (all_punct) {
                if (g_verbose_mode.load()) {
                    fprintf(stderr, "[TTS] Пропущен маркер: '%s'\n", text.c_str());
                }
                return "";
            }
        }
    }

    try {
        // WHY: спецтокены <|...|> вырезаем ПЕРВЫМИ. Ниже re_md_noise
        // удаляет '>' без '<': после него пары <|...|> уже не находятся,
        // и остаток вида "< eot_id" уезжал в XTTS (модель «читала»
        // спецразметку вслух). Повторное удаление в 17.4 (4232) становится
        // безвредным no-op.
        try {
            static const std::regex re_special_tts(
                R"(<\|[^|]*\|>)", std::regex::ECMAScript);
            result = std::regex_replace(result, re_special_tts, "");
        } catch (const std::regex_error&) {
            result = string_replace_all(result, "<|", " ");
            result = string_replace_all(result, "|>", " ");
        }

        // WHY: содержимое круглых скобок НЕ удаляем. Сервер XTTS
        // (_prepare_text_for_synthesis, шаг 5) заменяет '(' ')' на ', ' —
        // содержимое СОХРАНЯЕТСЯ. Если клиент тоже начнёт резать — смысл
        // потеряется.

        // WHY: квадратные скобки удаляются ЦЕЛИКОМ, включая содержимое.
        // В TTS-тексте '[...]' — это артефакт:
        //   • таймкоды Whisper: [14:32], [00:00:00];
        //   • метки звука: [Смех], [Музыка], [Аплодисменты];
        //   • имитация субтитров LLaMA: [пауза], [вздыхает].
        // XTTS на '[...]' либо произносит содержимое, либо «понтит»
        // на скобках. Чистим ТОЛЬКО здесь, на пути в TTS; консоль
        // показывает сырой visible_token.
        // WHY: std::regex с ограниченным квантификатором {0,300} на MSVC
        // рекурсивно матчит и на длинной строке бросает regex_error
        // (error_stack). Из-за этого управление падало в fallback ниже,
        // где ") " склеивалось в ")". Ручной проход не имеет лимита
        // рекурсии и работает за O(n).
        // Замена на ПРОБЕЛ, а не на "": иначе "Привет[пауза]мир"
        // превращается в "Приветмир" — два слова склеиваются в одно,
        // и XTTS произносит несуществующее слово.
        {
            std::string out;
            out.reserve(result.size());
            size_t i = 0;
            const size_t n = result.size();
            while (i < n) {
                if (result[i] == '[') {
                    size_t close = result.find(']', i + 1);
                    // Не нашли закрытия — оставляем символ как есть,
                    // чтобы не съесть остаток фразы целиком.
                    if (close != std::string::npos) {
                        // WHY: вместо пробела — запятая-пауза. Скобка
                        // ([пауза], [смех], таймкод) была интонационным
                        // разрывом; пробел склеивал соседние мысли в
                        // сплошной поток, а запятая восстанавливает паузу
                        // и согласована с сервером, который круглые
                        // скобки сам превращает в ", ". «Ты знаешь
                        // [пауза] я…» → «Ты знаешь, я…». Артефакт
                        // «слова ,» чистится regex'ом ниже (этот же try).
                        out += " , ";
                        i = close + 1;
                        continue;
                    }
                }
                out += result[i];
                ++i;
            }
            result = std::move(out);
        }

        // Чистка пробелов после удаления '[...]':
        //   «Привет  мир»       → «Привет мир»
        //   «Привет , мир»      → «Привет, мир»
        //   «( Привет)»         → «(Привет)»
        //   «Привет )»          → «Привет)»
        // WHY: std::regex отсюда убран полностью (16.5.2). MSVC бросал
        // error_paren на классе [\(\[] при КАЖДОМ вызове, статик не
        // инициализировался, и нормализация молча подменялась fallback'ом.
        // Сканер детерминирован, не бросает исключений и не требует
        // деградированной ветки — сообщение "fallback (spaces)" больше
        // не появится по построению. Пробел ПОСЛЕ ')' не трогаем:
        // его ставит ensure_space_after_closing_bracket.
        result = normalize_spaces_around_punct(result);
        trim_spaces_only(result);

        // WHY: фигурные скобки удаляются полностью — '{...}' обычно
        // служебные метки (плейсхолдеры, шаблоны), не смысл.
        // WHY: замена на пробел, не на "". "а{б}в" -> "а в", а не "ав":
        // удаление служебной метки не должно склеивать соседние слова.
        // Лишние пробелы схлопнутся ниже (re_spaces_tabs).
        static const std::regex re_curly(R"(\{[^{}]*\})", std::regex::ECMAScript);
        // WHY: запятая-пауза вместо пробела — по той же причине, что и
        // для квадратных скобок: {...} — вырезанная служебная метка,
        // на месте которой в речи был интонационный шов.
        result = std::regex_replace(result, re_curly, " , ");

        // WHY: markdown-разметка. «**жирный**» → «жирный»,
        // «_курсив_» → «курсив», «*курсив*» → «курсив» (НЕ терять
        // содержимое!). «~~зачёркнутый~~» → «зачёркнутый».
        //
        // WHY: '...' (три точки) — пауза-раздумье, XTTS её понимает.
        // Четыре и более точек — артефакт модели; схлопываем до '...'.
        static const std::regex re_bold_double(R"(\*\*([^*]+)\*\*)", std::regex::ECMAScript);
        static const std::regex re_bold_under(R"(__([^_]+)__)", std::regex::ECMAScript);
        static const std::regex re_italic_star(R"(\*([^*]+)\*)", std::regex::ECMAScript);
        static const std::regex re_italic_under(R"(_([^_]+)_)", std::regex::ECMAScript);
        static const std::regex re_strike(R"(~~([^~]+)~~)", std::regex::ECMAScript);
        static const std::regex re_multidot4(R"(\.{4,})", std::regex::ECMAScript);
        // WHY: '_' УБРАН. Разметка __bold__ и _italic_ уже снята выше
        // (re_bold_under / re_italic_under). Одиночное '_' — это
        // snake_case и часть URL. clean_text_for_tts вызывается РАНЬШЕ
        // send_tts_single_chunk, поэтому '_' в "my_page" исчезал ДО
        // обработки URL, и ссылка рвалась на два куска.
        // WHY: добавлен '<'. Раньше '>' удалялся без '<': битая пара
        // спецтокена превращалась в "< eot_id" и уходила в XTTS.
        static const std::regex re_md_noise(R"([#*~`><])", std::regex::ECMAScript);
        static const std::regex re_spaces_tabs(R"([ \t]+)", std::regex::ECMAScript);

        // WHY: пауза после ЦЕЛОГО схлопнутого блока. Когда модель
        // выделяла законченную мысль («**Стоп.** Теперь слушай»),
        // снятие разметки склеивало предложения без интонационного шва.
        // Правило: вставляем запятую ТОЛЬКО если сразу после блока
        // (через пробелы) начинается новая мысль — заглавная кириллица/
        // латиница, цифра, открывающая скобка или «. Если дальше
        // строчная («это *очень* важно») — это продолжение той же
        // мысли, пауза вредна, работаем по-старому. Кириллица в
        // lookahead проверяется байтами (std::regex ходит по char):
        // заглавные А-Я = \xD0[\x90-\xAF], Ё = \xD0\x81, « = \xC2\xAB.
        static const std::string md_pause_look =
            R"((?=\s*(?:\xD0[\x81\x90-\xAF]|[A-Z0-9(]|\xC2\xAB)))";
        static const std::regex re_bold_double_pause(
            std::string(R"(\*\*([^*]+)\*\*)") + md_pause_look,
            std::regex::ECMAScript);
        static const std::regex re_bold_under_pause(
            std::string(R"(__([^_]+)__)" ) + md_pause_look,
            std::regex::ECMAScript);
        static const std::regex re_italic_star_pause(
            std::string(R"(\*([^*]+)\*)" ) + md_pause_look,
            std::regex::ECMAScript);
        static const std::regex re_italic_under_pause(
            std::string(R"(_([^_]+)_)" ) + md_pause_look,
            std::regex::ECMAScript);
        static const std::regex re_strike_pause(
            std::string(R"(~~([^~]+)~~)") + md_pause_look,
            std::regex::ECMAScript);

        result = std::regex_replace(result, re_bold_double_pause, "$1, ");
        result = std::regex_replace(result, re_bold_under_pause, "$1, ");
        result = std::regex_replace(result, re_italic_star_pause, "$1, ");
        result = std::regex_replace(result, re_italic_under_pause, "$1, ");
        result = std::regex_replace(result, re_strike_pause, "$1, ");

        result = std::regex_replace(result, re_bold_double, "$1 ");
        result = std::regex_replace(result, re_bold_under, "$1 ");
        result = std::regex_replace(result, re_italic_star, "$1 ");
        result = std::regex_replace(result, re_italic_under, "$1 ");
        result = std::regex_replace(result, re_strike, "$1 ");
        result = std::regex_replace(result, re_multidot4, "...");
        result = std::regex_replace(result, re_md_noise, " ");
        result = std::regex_replace(result, re_spaces_tabs, " ");

        // WHY: вставки «, » и снятие разметки порождают «слово ,»
        // («**Важно**, что» → «Важно , что»). Чиним СРАЗУ здесь, а не
        // только в 17.3: ниже по 16.6 идут проверки P.S. и зачистка
        // ведущей пунктуации, которым нужен уже нормализованный текст.
        try {
            static const std::regex re_fix_space_before_punct(
                R"([ \t]+([,\.!\?;:]))", std::regex::ECMAScript);
            result = std::regex_replace(result, re_fix_space_before_punct, "$1");
        } catch (const std::regex_error&) {
            result = string_replace_all(result, " ,", ",");
            result = string_replace_all(result, " .", ".");
            result = string_replace_all(result, " !", "!");
            result = string_replace_all(result, " ?", "?");
            result = string_replace_all(result, " ;", ";");
            result = string_replace_all(result, " :", ":");
        }

        static const std::regex re_pps(R"(\bP\.P\.S\.?)", std::regex::ECMAScript | std::regex::icase);
        static const std::regex re_ps (R"(\bP\.S\.?)",    std::regex::ECMAScript | std::regex::icase);
        result = std::regex_replace(result, re_pps, "Пост-постскриптум");
        result = std::regex_replace(result, re_ps,  "Постскриптум");

        trim(result);
    } catch (const std::regex_error& e) {
        if (g_verbose_mode.load()) {
            fprintf(stderr, "[clean_text_for_tts] regex error: %s\n", e.what());
        }
        result = string_replace_all(result, "**", " ");
        result = string_replace_all(result, "__", " ");
        result = string_replace_all(result, "*", " ");
        result = string_replace_all(result, "_", " ");
        result = string_replace_all(result, "~~", " ");
        result = string_replace_all(result, "[", " ");
        result = string_replace_all(result, "]", " ");
        result = string_replace_all(result, "#", " ");
        result = string_replace_all(result, "~", " ");
        result = string_replace_all(result, "`", " ");
        result = string_replace_all(result, ">", " ");
        while (result.find("  ") != std::string::npos) {
            result = string_replace_all(result, "  ", " ");
        }
        trim(result);
    }

    result = strip_all_list_markers(result);

    {
        for (const auto& ps : {"P.P.S.", "P.S.", "PS."}) {
            std::string ps_lower = LowerCase(ps);
            std::string result_lower = LowerCase(result);
            size_t rlen = result.size();
            size_t plen = ps_lower.size();
            if (rlen >= plen) {
                std::string tail = result_lower.substr(rlen - plen);
                if (tail == ps_lower) {
                    result = result.substr(0, rlen - plen);
                    trim_spaces_only(result);
                }
            }
        }
        for (const auto& ps : {"P.P.S. ", "P.S. ", "PS. "}) {
            std::string ps_str = std::string(ps);
            std::string ps_lower = LowerCase(ps_str);
            std::string result_lower = LowerCase(result);
            if (result_lower.size() >= ps_lower.size() &&
                result_lower.substr(0, ps_lower.size()) == ps_lower) {
                result = result.substr(ps_str.size());
                trim_spaces_only(result);
            }
        }
    }

    // WHY: знаки препинания в начале фрагмента — это АРТЕФАКТ
    // (модель сгенерировала знак отдельным токеном перед фразой,
    // или split_after оставил знак в начале нового фрагмента).
    // XTTS v2 обучен на текстах, где фраза начинается с БУКВЫ.
    // '...' в СЕРЕДИНЕ и в КОНЦЕ — сохраняется.
    // '—' '–' '…' в СЕРЕДИНЕ и в КОНЦЕ — сохраняется.
    while (!result.empty()) {
        unsigned char c = static_cast<unsigned char>(result[0]);

        if (c == '.' || c == ',' || c == '!' || c == '?' ||
            c == ';' || c == ':') {
            result.erase(0, 1);
            trim_spaces_only(result);
            continue;
        }

        if (result.size() >= 3 &&
            static_cast<unsigned char>(result[0]) == 0xE2 &&
            static_cast<unsigned char>(result[1]) == 0x80 &&
            static_cast<unsigned char>(result[2]) == 0xA6) {
            result.erase(0, 3);
            trim_spaces_only(result);
            continue;
        }

        if (result.size() >= 3 &&
            static_cast<unsigned char>(result[0]) == 0xE2 &&
            static_cast<unsigned char>(result[1]) == 0x80 &&
            static_cast<unsigned char>(result[2]) == 0x94) {
            result.erase(0, 3);
            trim_spaces_only(result);
            continue;
        }

        if (result.size() >= 3 &&
            static_cast<unsigned char>(result[0]) == 0xE2 &&
            static_cast<unsigned char>(result[1]) == 0x80 &&
            static_cast<unsigned char>(result[2]) == 0x93) {
            result.erase(0, 3);
            trim_spaces_only(result);
            continue;
        }

        break;
    }

    result = insert_space_after_punct_before_capital(result);
    // WHY: финальный guarantee — после всех удалений (скобки, кавычки,
    // emoji, markdown) могли образоваться склейки. Чиним разделители.
    result = ensure_space_after_closing_bracket(result);
    return result;
}

// --- 16.7. Безопасное удаление фрагмента ---
// Удаляет fragment, только если он стоит на границе слова
// (иначе «<|eot_id|>» может «съесть» часть слова).
static std::string safe_remove_fragment(const std::string& text,
                                         const std::string& fragment) {
    if (fragment.empty()) return text;

    bool has_non_alpha = false;
    for (unsigned char c : fragment) {
        if (c < 0x80 && !std::isalpha(c)) {
            has_non_alpha = true;
            break;
        }
    }
    if (has_non_alpha) {
        return string_replace_all(text, fragment, "");
    }

    std::string result = text;
    size_t pos = 0;
    while ((pos = result.find(fragment, pos)) != std::string::npos) {
        bool left_ok = is_utf8_word_boundary(result, pos);
        bool right_ok = true;
        if (pos + fragment.size() < result.size()) {
            std::string right_char = utf8_first_char(result.substr(pos + fragment.size()));
            right_ok = !utf8_is_word_char(right_char);
        }
        if (left_ok && right_ok) {
            result.erase(pos, fragment.size());
        } else {
            pos += fragment.size();
        }
    }
    return result;
}


// --- 16.8. Схлопка знаков препинания ---
// «!!!» → «!», «?!» → «?», «!!» → «!», «??» → «?».
//
// ВАЖНО: «...» (три точки) НЕ схлопывается — это пауза-раздумье,
// XTTS её понимает. «....» и более (4+ точек) — артефакт модели,
// схлопывается до «...».
//
// Защита «...» сделана через placeholder из Private Use Area
// (\uE000-\uF8FF) — эти символы не встречаются в обычном тексте
// и не пересекаются с логикой схлопывания парных знаков.
static std::string collapse_punctuation_marks(const std::string& text) {
    std::string result = text;

    {
        static const std::regex re_dots4plus(R"(\.{4,})", std::regex::ECMAScript);
        result = std::regex_replace(result, re_dots4plus, "...");
    }

    static const std::string ellipsis_marker = "\uE000ELLIPSIS\uE000";
    result = string_replace_all(result, "...", ellipsis_marker);

    try {
        static const std::regex re_punct_group(
            R"(([.,!?])(?:\s*[.,!?])+)",
            std::regex::ECMAScript);

        std::string out;
        out.reserve(result.size());

        auto it_begin = std::sregex_iterator(result.begin(), result.end(), re_punct_group);
        auto it_end = std::sregex_iterator();
        size_t last_pos = 0;

        for (auto i = it_begin; i != it_end; ++i) {
            std::smatch match = *i;
            out += result.substr(last_pos, match.position() - last_pos);

            std::string group = match.str();
            bool has_q = group.find('?') != std::string::npos;
            bool has_e = group.find('!') != std::string::npos;
            bool has_d = group.find('.') != std::string::npos;

            char winner = '.';
            if (has_q)      winner = '?';
            else if (has_e) winner = '!';
            else if (has_d) winner = '.';
            else            winner = ',';

            out += winner;
            last_pos = match.position() + match.length();
        }
        out += result.substr(last_pos);
        result = std::move(out);
    } catch (const std::regex_error&) {
        while (result.find("!!") != std::string::npos)
            result = string_replace_all(result, "!!", "!");
        while (result.find("??") != std::string::npos)
            result = string_replace_all(result, "??", "?");
        while (result.find("..") != std::string::npos)
            result = string_replace_all(result, "..", ".");
    }

    result = string_replace_all(result, ellipsis_marker, "...");

    return result;
}


// --- 16.9. Удаление префикса имени ---
// «Адам: Привет» → «Привет». Работает только для начала строки.
// WHY: вызывается ТОЛЬКО из send_tts_single_chunk (17.3), после
//      clean_text_for_tts. В enqueue_tts_chunk (23.16.8.8) его больше нет —
//      иначе дублирование (C6): второй вызов работал бы на уже очищенном
//      тексте, и это было бы no-op, но лишней работой. Первый вызов —
//      на «сыром» тексте — мог не сработать, если clean_text_for_tts
//      менял начало фразы.
static std::string strip_dialog_prefixes(const std::string& text,
                                          const std::string& person,
                                          const std::string& bot,
                                          const std::string& symb) {
    std::string r = text;

    size_t start = 0;
    while (start < r.size()) {
        unsigned char c = static_cast<unsigned char>(r[start]);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0xA0) ++start;
        else break;
    }
    if (start > 0) r.erase(0, start);

    std::vector<std::string> names = { person, bot };
    std::sort(names.begin(), names.end(),
              [](const std::string& a, const std::string& b) {
                  return a.size() > b.size();
              });
    for (const auto& name : names) {
        std::string with_symb  = name + symb;
        std::string with_colon = name + ":";
        if (r.compare(0, with_symb.size(), with_symb) == 0) {
            r = r.substr(with_symb.size());
            break;
        } else if (r.compare(0, with_colon.size(), with_colon) == 0) {
            r = r.substr(with_colon.size());
            break;
        }
    }

    trim_spaces_only(r);
    return r;
}


// ============================================================================
// 17. АСИНХРОННАЯ ОТПРАВКА В XTTS
// ============================================================================
// Назначение: send_tts_async — единственная точка, где видимый текст
//   проходит нормализацию под XTTS. Один вызов = один HTTP-запрос.
//   Разбиение на чанки делается в 23.16.8.8 (по предложениям).
//
// Инварианты:
//   • g_tts_muted / g_cancel_tts_requests → немедленный выход.
//   • progress_callback отменяет HTTP при g_cancel_tts_requests.
//   • После всех замен — если text пуст, не отправляем.
//   • strip_dialog_prefixes вызывается ТОЛЬКО здесь (C6), после
//     clean_text_for_tts.
// Используется: 18.4 (TTS-воркер).

// --- 17.1. Вставка пробела между цифрой и буквой ---
// «2х2» → «2 х2» (для корректного произношения XTTS).
static std::string insert_space_between_digit_and_letter(const std::string& text) {
    std::string fixed;
    fixed.reserve(text.size() + 16);
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        size_t step = 1;
        if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;

        bool cur_is_digit = (c >= '0' && c <= '9');
        bool next_is_letter = false;
        if (i + step < n) {
            unsigned char nc = static_cast<unsigned char>(text[i + step]);
            if ((nc >= 'a' && nc <= 'z') || (nc >= 'A' && nc <= 'Z')) {
                next_is_letter = true;
            }
            else if ((nc == 0xD0 || nc == 0xD1) && i + step + 1 < n) {
                unsigned char nc2 = static_cast<unsigned char>(text[i + step + 1]);
                if (nc2 >= 0x80 && nc2 <= 0xBF) {
                    next_is_letter = true;
                }
            }
        }

        for (size_t k = 0; k < step && i + k < n; ++k) {
            fixed += text[i + k];
        }
        i += step;

        if (cur_is_digit && next_is_letter) {
            fixed += ' ';
        }
    }
    return fixed;
}


// --- 17.2. Удаление скобок с датой/временем ---
// «[14:32]» → удаляется. «[музыка]» → остаётся (не дата).
static std::string strip_datetime_brackets(const std::string& text) {
    std::string cleaned;
    cleaned.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (text[i] == '[') {
            size_t close = text.find(']', i + 1);
            if (close != std::string::npos && close > i + 1) {
                std::string inside = text.substr(i + 1, close - i - 1);
                bool is_datetime = false;

                for (size_t p = 0; p + 2 < inside.size(); ++p) {
                    if (inside[p] != ':') continue;
                    if (!std::isdigit(static_cast<unsigned char>(inside[p + 1])) ||
                        !std::isdigit(static_cast<unsigned char>(inside[p + 2]))) {
                        continue;
                    }
                    if (p == 0 ||
                        !std::isdigit(static_cast<unsigned char>(inside[p - 1]))) {
                        continue;
                    }
                    size_t left_digits = 0;
                    size_t q = p;
                    while (q > 0 &&
                           std::isdigit(static_cast<unsigned char>(inside[q - 1]))) {
                        left_digits++;
                        q--;
                    }
                    if (left_digits >= 1 && left_digits <= 2) {
                        is_datetime = true;
                        break;
                    }
                }

                if (!is_datetime &&
                    inside.find("года") != std::string::npos &&
                    inside.find_first_of("0123456789") != std::string::npos) {
                    is_datetime = true;
                }
                if (is_datetime) {
                    i = close + 1;
                    continue;
                }
            }
        }
        cleaned += text[i];
        ++i;
    }
    return cleaned;
}


// --- 17.3. Отправка одного чанка в XTTS ---
// Делает полную нормализацию текста + один HTTP-запрос.
static void send_tts_single_chunk(
    std::string text,
    const std::string& speaker_wav,
    const std::string& language,
    const std::string& tts_url,
    const std::string& stop_sequence,
    const std::string& bot_suffix,
    const std::string& user_suffix,
    const std::string& chat_symb,
    const std::string& person_name,
    const std::string& bot_name)
{
    if (text.empty()) return;

    text = insert_space_between_digit_and_letter(text);
    text = strip_datetime_brackets(text);

    std::vector<std::pair<std::string, std::string>> protected_patterns;

    thread_local const std::regex re_email(
        R"([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})",
        std::regex::ECMAScript);
    thread_local const std::regex re_ip(
        R"(\b(?:\d{1,3}\.){3}\d{1,3}\b)",
        std::regex::ECMAScript);
    thread_local const std::regex re_phone(
        R"(\+?\d{1,3}[\s\-]?\(?\d{3,5}\)?[\s\-]?\d{2,3}[\s\-]?\d{2,3})",
        std::regex::ECMAScript);
    thread_local const std::regex re_time(
        R"(\b([01]?[0-9]|2[0-3]):([0-5][0-9])(?::([0-5][0-9]))?\b)",
        std::regex::ECMAScript);
    thread_local const std::regex re_date_dots(
        R"(\b(0[1-9]|[12][0-9]|3[01])\.(0[1-9]|1[0-2])\.(\d{4})\b)",
        std::regex::ECMAScript);
    thread_local const std::regex re_decimal(
        R"(\b\d+[.,]\d+\b(?![\w-]))",
        std::regex::ECMAScript);
    thread_local const std::regex re_percent(
        R"(\b\d+(?:[.,]\d+)?\s*%)",
        std::regex::ECMAScript);
    // WHY: '\b' перед символом валюты не работает — и пробел, и '$'
    // относятся к non-word, границы между ними нет. "$100" не попадал
    // под защиту и разбирался общими правилами. Убираем \b у второй
    // альтернативы; у первой он сохранён (там начало — цифра).
    thread_local const std::regex re_currency(
        R"(\b\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?\s*(?:[$€£¥₽]|руб\.?|USD|EUR)|[$€£¥₽]\s*\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?)",
        std::regex::ECMAScript);
    // WHY: '\b' в std::regex считает \w только ASCII, поэтому граница
    // "кириллица -> точка" не детектируется и старая регулярка была
    // мертва. Убираем явный набор сокращений с финальной
    // точкой и негативный lookahead на букву — чтобы "г." в "г. Москва"
    // защищалось, а "г" в "гора" не трогалось.
    // Защита нужна, чтобы '.' внутри сокращения не считалась концом
    // предложения при чанковании и не схлопывалась collapse-правилами.
    thread_local const std::regex re_abbrev(
        R"((?:т\.\s?д|т\.\s?е|т\.\s?п|т\.\s?к|т\.\s?н|и\s?т\.\s?д|др|гг|г|ул|стр|корп|проф|акад|им|тов|руб|коп|см|напр)\.(?![А-Яа-яЁёA-Za-z]))",
        std::regex::ECMAScript);

    auto protect_pattern = [&](const std::regex& re, const std::string& prefix) {
        try {
            std::string processed;
            auto it_begin = std::sregex_iterator(text.begin(), text.end(), re);
            auto it_end = std::sregex_iterator();
            size_t last_pos = 0;
            for (auto i = it_begin; i != it_end; ++i) {
                std::smatch match = *i;
                processed += text.substr(last_pos, match.position() - last_pos);
                std::string marker = "@@" + prefix +
                    std::to_string(protected_patterns.size()) + "@@";
                protected_patterns.emplace_back(marker, match.str());
                processed += marker;
                last_pos = match.position() + match.length();
            }
            processed += text.substr(last_pos);
            text = processed;
        } catch (const std::regex_error&) {}
    };
    protect_pattern(re_email, "EMAIL");
    protect_pattern(re_ip, "IP");
    protect_pattern(re_time, "TIME");
    protect_pattern(re_date_dots, "DATE");
    protect_pattern(re_abbrev, "ABBR");
    protect_pattern(re_decimal, "DEC");
    protect_pattern(re_percent, "PCT");
    protect_pattern(re_currency, "CUR");
    protect_pattern(re_phone, "PHONE");

    try {
        thread_local const std::regex re_html_tag(R"(<[^>]*>)", std::regex::ECMAScript);
        text = std::regex_replace(text, re_html_tag, " ");
    } catch (const std::regex_error&) {
        text = string_replace_all(text, "<", " ");
        text = string_replace_all(text, ">", " ");
    }
    text = string_replace_all(text, "&nbsp;", " ");
    text = string_replace_all(text, "&amp;", "&");
    text = string_replace_all(text, "&lt;", "<");
    text = string_replace_all(text, "&gt;", ">");
    text = string_replace_all(text, "&quot;", "\"");
    text = string_replace_all(text, "&#39;", "'");
    text = string_replace_all(text, "&apos;", "'");
    text = string_replace_all(text, "&mdash;", "-");
    text = string_replace_all(text, "&ndash;", "-");
    text = string_replace_all(text, "&hellip;", "...");

    text = string_replace_all(text, "\xE2\x80\x9C", "\"");
    text = string_replace_all(text, "\xE2\x80\x9D", "\"");
    text = string_replace_all(text, "\xE2\x80\x98", "'");
    text = string_replace_all(text, "\xE2\x80\x99", "'");
    // WHY: «ёлочки» (U+00AB / U+00BB) и „лапки“ (U+201E) раньше не
    // обрабатывались вообще и уходили в XTTS как есть. Приводим их
    // к ASCII-кавычкам, которые снимаются ниже через re_quotes_double
    // с сохранением содержимого и пробела-разделителя.
    text = string_replace_all(text, "\xC2\xAB", "\"");        // «
    text = string_replace_all(text, "\xC2\xBB", "\"");        // »
    text = string_replace_all(text, "\xE2\x80\x9E", "\"");    // „
    text = string_replace_all(text, "\xE2\x80\x9F", "\"");    // ‟
    text = string_replace_all(text, "\xE2\x80\xB9", "'");     // ‹
    text = string_replace_all(text, "\xE2\x80\xBA", "'");     // ›
    // WHY: '—' (U+2014, длинное тире), '–' (U+2013, короткое тире)
    // и '…' (U+2026, многоточие) НЕ заменяем. XTTS v2 понимает их
    // как паузу с интонацией; сервер (_get_silence_duration) даёт
    // для них 0.20/0.16. Замена на '-' ломает интонацию.
    text = string_replace_all(text, "\xC2\xA0", " ");

    {
        std::string clean;
        clean.reserve(text.size());
        size_t i = 0;
        while (i < text.size()) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            size_t step = 1;
            uint32_t cp = c;
            if ((c & 0xE0) == 0xC0) {
                step = 2;
                if (i + 1 < text.size()) {
                    cp = ((c & 0x1F) << 6) |
                         (static_cast<unsigned char>(text[i + 1]) & 0x3F);
                }
            } else if ((c & 0xF0) == 0xE0) {
                step = 3;
                if (i + 2 < text.size()) {
                    cp = ((c & 0x0F) << 12) |
                         ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
                         (static_cast<unsigned char>(text[i + 2]) & 0x3F);
                }
            } else if ((c & 0xF8) == 0xF0) {
                step = 4;
                if (i + 3 < text.size()) {
                    cp = ((c & 0x07) << 18) |
                         ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
                         ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
                         (static_cast<unsigned char>(text[i + 3]) & 0x3F);
                }
            }
            bool is_emoji =
                (cp >= 0x1F300 && cp <= 0x1FAFF) ||
                (cp >= 0x2600 && cp <= 0x27BF) ||
                (cp >= 0x1F000 && cp <= 0x1F2FF) ||
                (cp >= 0x1F1E6 && cp <= 0x1F1FF) ||
                (cp == 0x200D) ||
                (cp >= 0xFE00 && cp <= 0xFE0F) ||
                // WHY: стрелки, геометрия, звёзды, © ® ™ ° ¼½¾ ± × ÷ № •
                // читаются XTTS непредсказуемо («стрелка», пропуск,
                // сломанный слог). Пауза « , » согласована с эмодзи-
                // политикой; тире/многоточие (2013/2014/2026) не задеты.
                (cp >= 0x2190 && cp <= 0x21FF) ||
                (cp >= 0x2B00 && cp <= 0x2BFF) ||
                (cp >= 0x25A0 && cp <= 0x25FF) ||
                (cp == 0x00A9) || (cp == 0x00AE) || (cp == 0x2122) ||
                (cp == 0x00B0) ||
                (cp >= 0x00BC && cp <= 0x00BE) ||
                (cp == 0x00B1) || (cp == 0x00D7) || (cp == 0x00F7) ||
                (cp == 0x2116) ||
                (cp >= 0x2022 && cp <= 0x2023);
            if (!is_emoji) {
                clean.append(text, i, step);
            } else {
                // WHY: эмодзи — это токен-разделитель в живой речи и
                // почти всегда конец микро-мысли ("Отлично! 😊").
                // Запятая-пауза вместо пробела: «Привет🙂мир» →
                // «Привет, мир». Хвостовые артефакты («! ,») схлопнут
                // правила ниже (17.3: ",." / ",!" / "! ,").
                clean += " , ";
            }
            i += step;
        }
        text = std::move(clean);
    }
    text = string_replace_all(text, ":)", " ");
    text = string_replace_all(text, ":-)", " ");
    text = string_replace_all(text, ":(", " ");
    text = string_replace_all(text, ":-(", " ");
    text = string_replace_all(text, ";)", " ");
    text = string_replace_all(text, ";-)", " ");
    text = string_replace_all(text, ":D", " ");
    text = string_replace_all(text, ":P", " ");
    text = string_replace_all(text, "=)", " ");
    text = string_replace_all(text, "=(", " ");

    try {
        std::vector<std::pair<std::string, std::string>> saved_contractions;
        thread_local const std::regex re_contractions("\\b\\w+'\\w+\\b", std::regex::ECMAScript);
        {
            std::string protected_text;
            auto it_begin = std::sregex_iterator(text.begin(), text.end(), re_contractions);
            auto it_end = std::sregex_iterator();
            size_t last_pos = 0;
            for (auto i = it_begin; i != it_end; ++i) {
                std::smatch match = *i;
                protected_text += text.substr(last_pos, match.position() - last_pos);
                std::string marker = "@@CONTR" +
                    std::to_string(saved_contractions.size()) + "@@";
                saved_contractions.emplace_back(marker, match.str());
                protected_text += marker;
                last_pos = match.position() + match.length();
            }
            protected_text += text.substr(last_pos);
            text = protected_text;
        }
        // WHY: снятие кавычек не должно склеивать слово с соседним.
        // 'сказал "привет"и ушёл' -> 'сказал  привет и ушёл' (двойной
        // пробел схлопнется ниже), а не 'сказал приветi ушёл'.
        // Содержимое СОХРАНЯЕТСЯ — это safety, не вырезание смысла.
        thread_local const std::regex re_quotes_double("\"([^\"]*)\"", std::regex::ECMAScript);
        text = std::regex_replace(text, re_quotes_double, " $1 ");
        thread_local const std::regex re_quotes_single("'([^']*)'", std::regex::ECMAScript);
        text = std::regex_replace(text, re_quotes_single, " $1 ");
        for (const auto& p : saved_contractions) {
            text = string_replace_all(text, p.first, p.second);
        }
        // WHY: safety-зачистка «висячих» кавычек. Пары сняты выше, но
        // ОДИНОЧКА без пары (оборванный чанк, «Он сказал "привет»)
        // уходила в XTTS как есть — модель читала «кавычка» или ломала
        // интонацию. Правила:
        //   • ASCII " удаляется ВСЕГДА — после снятия пар легитимных
        //     случаев не осталось (дюймы/часы в речи не произносятся);
        //   • ' удаляется ТОЛЬКО если он НЕ внутри слова: апостроф
        //     английских контракций (don't) восстановлен строкой выше
        //     и окружён буквами с обеих сторон — сохраняем; пары
        //     'цитата' уже сняты; одиночные — убираем.
        {
            std::string clean_q;
            clean_q.reserve(text.size());
            bool prev_word = false;
            size_t qi = 0;
            while (qi < text.size()) {
                unsigned char qc = static_cast<unsigned char>(text[qi]);
                if (qc == '"') {
                    ++qi;
                    continue;
                }
                if (qc == '\'') {
                    bool next_word = (qi + 1 < text.size());
                    if (next_word) {
                        unsigned char ncq =
                            static_cast<unsigned char>(text[qi + 1]);
                        next_word = (std::isalnum(ncq) != 0) || ncq >= 0x80;
                    }
                    if (prev_word && next_word) {
                        clean_q += '\'';
                    }
                    ++qi;
                    continue;
                }
                size_t step_q = 1;
                if ((qc & 0xE0) == 0xC0) step_q = 2;
                else if ((qc & 0xF0) == 0xE0) step_q = 3;
                else if ((qc & 0xF8) == 0xF0) step_q = 4;
                if (qi + step_q > text.size()) step_q = 1;
                clean_q.append(text, qi, step_q);
                // «Словесность»: латиница/цифра или любой многобайтный
                // лид-байт (кириллица) — слово; пробел/пунктуация — нет.
                prev_word = (std::isalnum(qc) != 0) || qc >= 0x80;
                qi += step_q;
            }
            text = std::move(clean_q);
        }
    } catch (const std::regex_error&) {
        text = string_replace_all(text, "\"", "");
        text = string_replace_all(text, "'", "");
    }

    try {
        thread_local const std::regex re_link_md(
            R"(\[([^\]]*)\]\(([^)\s]+)\))", std::regex::ECMAScript);
        {
            std::string result;
            auto it_begin = std::sregex_iterator(text.begin(), text.end(), re_link_md);
            auto it_end = std::sregex_iterator();
            size_t last_pos = 0;
            for (auto i = it_begin; i != it_end; ++i) {
                std::smatch match = *i;
                result += text.substr(last_pos, match.position() - last_pos);
                std::string link_text = match[1].str();
                std::string url = match[2].str();
                if (link_text.length() > 2 &&
                    link_text != "ссылка" && link_text != "link") {
                    result += link_text + ". ";
                } else {
                    result += url_to_speech(url) + ". ";
                }
                last_pos = match.position() + match.length();
            }
            result += text.substr(last_pos);
            text = result;
        }
        thread_local const std::regex re_bare_url(
            R"(https?://[^\s<>]+|www\.[^\s<>]+)", std::regex::ECMAScript);
        {
            std::string result;
            auto it_begin = std::sregex_iterator(text.begin(), text.end(), re_bare_url);
            auto it_end = std::sregex_iterator();
            size_t last_pos = 0;
            for (auto i = it_begin; i != it_end; ++i) {
                std::smatch match = *i;
                result += text.substr(last_pos, match.position() - last_pos);
                result += url_to_speech(match.str()) + ". ";
                last_pos = match.position() + match.length();
            }
            result += text.substr(last_pos);
            text = result;
        }
    } catch (const std::regex_error&) {
        text = string_replace_all(text, "<", " ");
        text = string_replace_all(text, ">", " ");
    }

    try {
        thread_local const std::regex re_curly(R"(\{[^{}]*\})", std::regex::ECMAScript);
        bool changed = true;
        int iteration = 0;
        while (changed && iteration < 10) {
            changed = false;
            iteration++;
            std::string t1 = std::regex_replace(text, re_curly, " ");
            if (t1 != text) { text.swap(t1); changed = true; }
        }
    } catch (const std::regex_error&) {
        text = string_replace_all(text, "{", " ");
        text = string_replace_all(text, "}", " ");
    }

    text = strip_all_list_markers(text);

    text = string_replace_all(text, "|", " ");
    text = string_replace_all(text, "\\", " ");

    try {
        // WHY: полный набор пунктуации. Раньше запятая/;/: отсутствовали,
        // а артефакт «мир ,» активно порождался выше: снятие кавычек
        // («мир», → " мир ,"), замена эмодзи на пробел, склейка чанков.
        // XTTS на «мир ,» делал паузу ДО запятой с broken-интонацией.
        thread_local const std::regex re_space_before_punct_full(
            R"([ \t]+([,\.!\?;:]))", std::regex::ECMAScript);
        text = std::regex_replace(text, re_space_before_punct_full, "$1");
    } catch (const std::regex_error&) {
        text = string_replace_all(text, " !", "!");
        text = string_replace_all(text, " ?", "?");
        text = string_replace_all(text, " .", ".");
        text = string_replace_all(text, " ,", ",");
        text = string_replace_all(text, " ;", ";");
        text = string_replace_all(text, " :", ":");
    }

    text = collapse_punctuation_marks(text);

    while (text.find(",,") != std::string::npos) {
        text = string_replace_all(text, ",,", ",");
    }
    text = string_replace_all(text, ". ,", ". ");
    text = string_replace_all(text, "! ,", "! ");
    text = string_replace_all(text, "? ,", "? ");
    while (text.find(", ,") != std::string::npos) {
        text = string_replace_all(text, ", ,", ", ");
    }
    while (text.find("  ") != std::string::npos) {
        text = string_replace_all(text, "  ", " ");
    }
    trim_spaces_only(text);
    if (text.empty()) return;

    for (const auto& p : protected_patterns) {
        text = string_replace_all(text, p.first, p.second);
    }

    // C6: strip_dialog_prefixes — единственное место (после clean_text_for_tts).
    text = strip_dialog_prefixes(text, person_name, bot_name, chat_symb);
    if (text.empty()) return;

    if (!stop_sequence.empty()) text = safe_remove_fragment(text, stop_sequence);
    if (!bot_suffix.empty())    text = safe_remove_fragment(text, bot_suffix);
    if (!user_suffix.empty())   text = safe_remove_fragment(text, user_suffix);
    trim_spaces_only(text);
    if (text.empty()) return;

    // WHY: ',' в конце фрагмента НЕ удаляем. ', ' — это незавершённая
    // интонация, XTTS понимает как продолжение. Сервер оставляет ','
    // в конце и даёт паузу 0.08.
    text = string_replace_all(text, ",.", ".");
    text = string_replace_all(text, ",!", "!");
    text = string_replace_all(text, ",?", "?");
    // WHY: protected_patterns восстановлены прямо выше — телефон
    // "+7 (912) 345" или дата могли вернуться без разделителя.
    // Guarantee-правило ставим ПОСЛЕ восстановления, до JSON.
    text = ensure_space_after_closing_bracket(text);
    trim_spaces_only(text);
    if (text.empty()) return;

    if (text == "eo" || text == "Eo" || text == "t_id" || text == "id" ||
        text == "eot" || text == speaker_wav) {
        return;
    }

    {
        int open_paren = 0, open_bracket = 0, open_curly = 0;
        for (char c : text) {
            if      (c == '(') open_paren++;
            else if (c == ')') open_paren--;
            else if (c == '[') open_bracket++;
            else if (c == ']') open_bracket--;
            else if (c == '{') open_curly++;
            else if (c == '}') open_curly--;
        }
        if (open_paren > 0 || open_bracket > 0 || open_curly > 0) {
            if (g_verbose_mode.load()) {
                fprintf(stderr,
                    "[TTS] Дополняю незакрытые скобки: (x%d [x%d {x%d — '%s'\n",
                    open_paren, open_bracket, open_curly, text.c_str());
            }
            for (int i = 0; i < open_paren;   ++i) text += ')';
            for (int i = 0; i < open_bracket; ++i) text += ']';
            for (int i = 0; i < open_curly;   ++i) text += '}';
        }
    }

    auto escape_json = [](const std::string& s) -> std::string {
        std::string result;
        result.reserve(s.size());
        for (unsigned char c : s) {
            switch (c) {
                case '"':  result += "\\\""; break;
                case '\\': result += "\\\\"; break;
                case '\b': result += "\\b";  break;
                case '\f': result += "\\f";  break;
                case '\n': result += "\\n";  break;
                case '\r': result += "\\r";  break;
                case '\t': result += "\\t";  break;
                default:
                    if (c >= 32 && c != 127) result += static_cast<char>(c);
                    else {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x",
                            static_cast<unsigned int>(c));
                        result += buf;
                    }
            }
        }
        return result;
    };
    std::string data = "{\"text\":\"" + escape_json(text) + "\", "
        "\"language\":\"" + escape_json(language) + "\", "
        "\"speaker_wav\":\"" + escape_json(speaker_wav) + "\"}";
    std::string full_url = tts_url + "tts_to_audio/";
    CURL* http_handle = curl_easy_init();
    if (http_handle) {
        struct curl_slist* headers = nullptr;
        headers = curl_slist_append(headers, "Content-Type: application/json");
        curl_easy_setopt(http_handle, CURLOPT_TIMEOUT, 60L);
        curl_easy_setopt(http_handle, CURLOPT_CONNECTTIMEOUT, 15L);
        // WHY: см. 12.4 — потокобезопасность curl в многопоточном процессе.
        curl_easy_setopt(http_handle, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(http_handle, CURLOPT_XFERINFOFUNCTION, progress_callback);
        curl_easy_setopt(http_handle, CURLOPT_XFERINFODATA, nullptr);
        curl_easy_setopt(http_handle, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(http_handle, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(http_handle, CURLOPT_URL, full_url.c_str());
        curl_easy_setopt(http_handle, CURLOPT_POSTFIELDS, data.c_str());
        curl_easy_setopt(http_handle, CURLOPT_POSTFIELDSIZE, (long)data.size());
        curl_easy_setopt(http_handle, CURLOPT_VERBOSE, 0L);
        std::string responseData;
        curl_easy_setopt(http_handle, CURLOPT_WRITEDATA, &responseData);
        curl_easy_setopt(http_handle, CURLOPT_WRITEFUNCTION, WriteCallback);
        CURLcode res = curl_easy_perform(http_handle);
        if (res == CURLE_ABORTED_BY_CALLBACK) {
            if (g_verbose_mode.load()) {
                fprintf(stderr, "[TTS] Запрос отменён (stop/barge-in)\n");
            }
        } else if (res != CURLE_OK && g_verbose_mode.load()) {
            fprintf(stderr, "[TTS] cURL ошибка: %s\n", curl_easy_strerror(res));
        }
        curl_slist_free_all(headers);
        curl_easy_cleanup(http_handle);
    }
}


// --- 17.4. Публичная отправка: очистка + один HTTP ---
static void send_tts_async(const TtsRequest& req) {
    if (req.text.empty()) return;
    if (g_tts_muted.load()) return;
    if (g_cancel_tts_requests.load()) return;

    std::string text = clean_text_for_tts(req.text);
    if (text.empty()) return;

    try {
        static const std::regex re_special_token(R"(<\|[^|]*\|>)",
                                                  std::regex::ECMAScript);
        text = std::regex_replace(text, re_special_token, "");
    } catch (const std::regex_error&) {}

    if (text.empty()) return;

    send_tts_single_chunk(text, req.voice, req.language, req.url,
        req.stop_seq, req.bot_sfx, req.user_sfx,
        req.chat_symb, req.person, req.bot);
}


// ============================================================================
// 18. TTS-ОЧЕРЕДЬ И ВОРКЕР
// ============================================================================
// Назначение: один фоновый поток обрабатывает запросы из g_tts_queue.
//   Основной цикл не блокируется на HTTP-запросах и продолжает генерировать.
//
// Инварианты:
//   • TtsRequest = один HTTP-запрос. Разбиение на чанки — в 23.16.8.8.
//   • g_tts_busy = true на время HTTP; g_tts_queue_cv.wait_for(100ms).
//   • При g_cancel_tts_requests или g_tts_muted — запрос пропускается.
//   • g_last_tts_text обновляется здесь (update_last=true) — только то,
//     что реально отправлено в TTS. Команда «повтори» берёт отсюда.
//   • C3: Порядок блокировок — g_last_tts_mutex → g_tts_queue_mutex.
//     g_last_tts_text обновляется ДО взятия g_tts_queue_mutex, чтобы
//     не держать очередь на время обновления строки.
//   • C4: Команды (delete/reset/call_*) очищают g_last_tts_text перед
//     enqueue_tts, чтобы «повтори» не озвучил предыдущий ответ.
//   • C5: repeat заменяет g_last_tts_text и вызывает enqueue_tts с
//     update_last=false, чтобы не дублировать.
// Используется: 22.33 (запуск воркера), 23.16.8.8 (enqueue).

// --- 18.1. Постановка запроса в очередь ---
// update_last = true  — добавить текст к g_last_tts_text (нормальный ход).
// update_last = false — не трогать g_last_tts_text (repeat уже установил).
static void enqueue_tts(TtsRequest req, bool update_last = true) {
    if (g_cancel_tts_requests.load()) return;
    if (g_tts_muted.load()) return;
    // C3: Порядок блокировок — g_last_tts_mutex → g_tts_queue_mutex.
    // WHY: раньше g_last_tts_text дописывался ДО повторной проверки
    // cancel/muted под локом очереди: запрос дропался, а «повтори»
    // озвучил бы текст, который никогда не произносился. Теперь оба
    // лока вложены в документированном порядке (last → queue), и
    // «обновил last ⇒ точно поставил в очередь» атомарно.
    std::lock_guard<std::mutex> lk_last(g_last_tts_mutex);
    std::lock_guard<std::mutex> lock(g_tts_queue_mutex);
    if (update_last && !req.text.empty()) {
        if (!g_last_tts_text.empty()) g_last_tts_text += " ";
        g_last_tts_text += req.text;
    }
    // Повторная проверка под локом: флаг мог измениться между
    // проверкой сверху и взятием лока.
    if (g_cancel_tts_requests.load()) return;
    if (g_tts_muted.load()) return;
    g_tts_queue.push_back(std::move(req));
    g_tts_queue_cv.notify_one();
}

// --- 18.3. Очистка очереди ---
static void clear_tts_queue() {
    std::lock_guard<std::mutex> lock(g_tts_queue_mutex);
    g_tts_queue.clear();
}


// --- 18.4. TTS-воркер ---
static void tts_worker_func() {
    while (true) {
        TtsRequest req;
        {
            std::unique_lock<std::mutex> lock(g_tts_queue_mutex);
            g_tts_queue_cv.wait_for(lock, std::chrono::milliseconds(100), [] {
                return !g_tts_queue.empty() || !g_tts_worker_running.load();
            });
            if (g_tts_queue.empty()) {
                if (!g_tts_worker_running.load()) break;
                continue;
            }
            req = std::move(g_tts_queue.front());
            g_tts_queue.pop_front();
        }
        // WHY: между pop_front и g_tts_busy.store(true) было окно, в
        // котором очередь уже пуста, но busy == false. wait_for_tts_idle
        // (22.35) проверяет busy — и возвращается сразу, не дожидаясь
        // реальной обработки. Ставим busy ДО проверки флагов отмены,
        // чтобы окно закрыть.
        g_tts_busy.store(true);
        if (g_cancel_tts_requests.load() || g_tts_muted.load()) {
            g_tts_busy.store(false);
            continue;
        }

        send_tts_async(req);
        g_tts_busy.store(false);
    }
}

// ============================================================================
// 19. КОНСОЛЬНЫЙ ВЫВОД
// ============================================================================
// Назначение: единая точка печати в консоль — имени, реплики, статуса,
//   заголовка окна.
//
// Инварианты:
//   • g_console_mutex — recursive: print_replica может вызываться из вложенных.
//   • g_need_blank_before_next = true ставится после append_status_to_current_line.
//   • print_user_prompt выставляет g_initial_prompt_printed = true.
//   • Любая запись в stdout идёт под g_console_mutex.
// Используется: 22.35, 23.8, 23.9, 23.18, 23.21.

// --- 19.1. Выравнивание имени до 4 символов ---
static std::string make_padded_name(const std::string& name) {
    std::string padded = name;
    while (utf8_length(padded) < 4) padded += " ";
    return padded;
}


// --- 19.2. Разделитель пар реплик ---
// Печатает пустую строку, только если g_need_blank_before_next == true.
static void begin_new_pair() {
    if (g_need_blank_before_next) {
        std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
        printf("\n");
        fflush(stdout);
    }
}


// --- 19.3. Печать реплики ---
static void print_replica(const std::string& color, const std::string& name,
                          const std::string& text, const std::string& status) {
    std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
    std::string padded = make_padded_name(name);
    printf("%s%s%s: %s", color.c_str(), padded.c_str(), C_RESET, text.c_str());
    if (!status.empty()) {
        printf(" ");
        printf("%s[%s]%s", C_CMD, status.c_str(), C_RESET);
    }
    printf("\n");
    fflush(stdout);
}


// --- 19.4. Печать префикса бота ---
// Печатает «Эмма: » без перевода строки — токены дописываются в ту же строку.
static void print_bot_prefix(const std::string& bot_name) {
    std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
    std::string padded = make_padded_name(bot_name);
    printf("%s%s%s: ", C_BOT, padded.c_str(), C_RESET);
    fflush(stdout);
}


// --- 19.5. Печать приглашения пользователя ---
// Печатает «Адам: » без перевода строки — реплика допишется в 23.8.
static void print_user_prompt(const std::string& person) {
    std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
    if (g_need_blank_before_next) {
        printf("\n");
        fflush(stdout);
    }
    std::string padded = make_padded_name(person);
    printf("%s%s%s: ", C_USER, padded.c_str(), C_RESET);
    fflush(stdout);
    g_initial_prompt_printed = true;
    g_need_blank_before_next = false;
#ifdef _WIN32
    // Запоминаем ряд, на котором стоит приглашение. Читаем ПОСЛЕ печати,
    // поэтому ряд точный даже если перед приглашением была пустая строка.
    // Сбой чтения (перенаправленный вывод) — ряд остаётся прежним,
    // в 23.8 сработает запасной путь.
    {
        HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        CONSOLE_SCREEN_BUFFER_INFO csbi;
        if (GetConsoleScreenBufferInfo(hOut, &csbi)) {
            g_user_prompt_row = csbi.dwCursorPosition.Y;
        }
    }
#endif
}


// --- 19.6. Обновление заголовка окна ---
// Windows — SetConsoleTitleW; POSIX — ANSI escape.
static void update_console_title(const std::string& bot_name,
                                   const std::string& status) {
    std::string title = "Talk-LLaMA | " + bot_name + " | " + status;
    {
        std::lock_guard<std::mutex> lock(g_console_title_mutex);
        if (title == g_last_console_title) return;
        g_last_console_title = title;
    }
#ifdef _WIN32
    std::wstring wtitle = console::UTF8toUTF16(title);
    SetConsoleTitleW(wtitle.c_str());
#else
    printf("\033]0;%s\007", title.c_str());
    fflush(stdout);
#endif
}


// --- 19.7. Дописать статус в текущую строку ---
// «Эмма: Привет! [tts]\n». После — g_need_blank_before_next = true.
static void append_status_to_current_line(const std::string& status,
                                            const std::string& color) {
    std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
    printf(" %s[%s]%s\n", color.c_str(), status.c_str(), C_RESET);
    fflush(stdout);
    g_need_blank_before_next = true;
}


// ============================================================================
// 20. АУДИО-ПОТОК
// ============================================================================
// Назначение: читает микрофон, детектирует речь энергетическим VAD,
//   транскрибирует Whisper, отправляет текст в основной поток через
//   g_pending_llm_request.
//
// ВАЖНО: аудио-поток НЕ трогает TTS-очередь напрямую. При barge-in он
//   только ставит g_interrupt_reason = VAD_SPEECH. Основной цикл в 23.16.1
//   централизованно делает clear_tts_queue / cancel / semaphore.
//
// Инварианты:
//   • Все временные метки — double (см. 5.14).
//   • barge_in_start_ms == 0.0 — нет активного barge-in-кандидата.
//   • speak_len > 0.5 — иначе короткий шум не идёт в Whisper.
//   • no_speech < 0.6 — иначе сегмент считается «нет речи».
//   • Barge-in захватывает речь пользователя: сразу после срабатывания
//     speech_active = true, speech_start_ms = current_time,
//     barge_in_start_ms = 0. Реплика, перебившая бота, не теряется.
//   • И5: audio_async ≥ max_segment_ms (30 с) — задаётся в 22.10.
//   • И6: при аварийном сегментировании (20.10) и обычном конце (20.11)
//     захват идёт от speech_start_ms через capture_ms_for_segment,
//     а не фиксированный voice_ms. Потолок — MAX_SEGMENT_MS.
// Используется: 22.33 (запуск потока).

void audio_input_thread_func(whisper_context* ctx_wsp,
                             const whisper_params& params,
                             audio_async& audio_ref) {
    g_audio_thread_running.store(true);

    // --- 20.1. Локальное состояние VAD ---
    // double: сравнения с get_current_time_ms() (double) без warning'ов.
    bool speech_active = false;
    double speech_start_ms = 0.0;
    double last_speech_end_ms = get_current_time_ms();
    double barge_in_start_ms = 0.0;

    double silence_timeout_ms = static_cast<double>(params.vad_last_ms);
    if (silence_timeout_ms < 1500.0) silence_timeout_ms = 1500.0;

    const double max_segment_ms = static_cast<double>(MAX_SEGMENT_MS);

    bool tts_allowed_prev = true;
    {
        std::string dummy;
        allow_xtts_file(dummy, 1);
    }

    if (g_verbose_mode.load()) {
        fprintf(stderr, "[AudioInput] Поток запущен: silence=%.0f мс, "
                "max_segment=%.0f мс, soft_limit=%d токенов, "
                "interrupt_ms=%d\n",
                silence_timeout_ms, max_segment_ms,
                g_soft_limit_tokens.load(), params.interrupt_ms);
    }

    std::vector<float> pcmf32_cur;
    pcmf32_cur.reserve(2000 * WHISPER_SAMPLE_RATE / 1000);

    while (!g_shutting_down.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(INTERRUPT_CHECK_MS));
        if (g_shutting_down.load()) break;

        // --- 20.2. Принудительный сброс VAD ---
        // Ставится из main при stop/reset/call/delete/regen. Сбрасываем
        // локальное состояние и накопленный текст, чтобы новый ход начался
        // с чистого листа.
        if (g_force_vad_reset.load()) {
            speech_active = false;
            g_speech_active.store(false);
            speech_start_ms = 0.0;
            barge_in_start_ms = 0.0;
            last_speech_end_ms = get_current_time_ms();
            {
                std::lock_guard<std::mutex> lock(g_display_mutex);
                g_display_text.clear();
            }
            {
                std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                g_accumulated_text.clear();
            }
            // WHY: «стоп»/reset очищали аккумулятор и pending в main, но
            // аудио-поток, висевший в transcribe, ставил
            // g_pending_llm_request=true ПОСЛЕ этой очистки (а его
            // собственная 20.2 pending не трогала) — main отправлял в LLM
            // фразу из убитой эпохи. Чистим pending здесь же.
            {
                std::lock_guard<std::mutex> lock(g_pending_llm_mutex);
                g_pending_llm_request.store(false);
                g_pending_llm_text.clear();
            }
            g_pending_continue_request.store(false);
            // WHY: единственная санкционированная точка стирания кольцевого
            // буфера из аудио-потока: состояние речи только что сброшено
            // (stop/reset/call/delete/regen), терять нечего. Эхо TTS и
            // хвосты старой эпохи уходят вместе с буфером.
            audio_ref.clear();
            g_force_vad_reset.store(false);
            continue;
        }

        // --- 20.3. Если идёт сброс контекста — ждём ---
        if (g_reset_in_progress.load()) {
            std::unique_lock<std::mutex> lock(g_reset_mutex);
            g_reset_cv.wait(lock, [] { return !g_reset_in_progress.load(); });
            continue;
        }

        // --- 20.4. Push-to-talk ---
        if (params.push_to_talk) {
            std::string hk;
            {
                std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                hk = g_hotkey_pressed;
            }
            if (hk != "Alt") {
                audio_ref.clear();
                continue;
            }
        }

        double current_time = get_current_time_ms();

        pcmf32_cur.clear();
        audio_ref.get(2000, pcmf32_cur);
        if (pcmf32_cur.empty()) continue;

        // --- 20.5. Управление семафором XTTS ---
        bool should_allow_tts = !speech_active &&
                                g_interrupt_reason.load() == InterruptReason::NONE &&
                                !g_reset_in_progress.load() &&
                                !g_tts_muted.load();
        if (should_allow_tts != tts_allowed_prev) {
            std::string dummy;
            allow_xtts_file(dummy, should_allow_tts ? 1 : 0);
            tts_allowed_prev = should_allow_tts;
        }

        BotState state = g_bot_state.load();

        // --- 20.6. Энергетический VAD ---
        int vad_result = vad_simple_int(pcmf32_cur, WHISPER_SAMPLE_RATE,
            static_cast<int>(params.vad_last_ms), params.vad_thold,
            params.freq_thold, params.print_energy, params.vad_start_thold);

        // --- 20.7. Мгновенная остановка XTTS при VAD-хите ---
        if (vad_result == 1) {
            std::string dummy;
            allow_xtts_file(dummy, 0);
            // WHY: allow_xtts_file кэширует значение глобально, а
            // tts_allowed_prev — локально. Одиночный vad=1 в GENERATING
            // (щелчок/кашель, короче interrupt_ms) писал 0 в файл-семафор,
            // не трогая tts_allowed_prev: 20.5 дальше считал «разрешено»
            // == кэшу и НЕ восстанавливал 1 — озвучка молчала до конца
            // следующей реплики пользователя.
            tts_allowed_prev = false;
        }

        // --- 20.8. Barge-in во время генерации ---
        // Как только пользователь заговорил и удерживает речь дольше
        // interrupt_ms — ставим прерывание и НАЧИНАЕМ захват речи.
        // Иначе первые слова пользователя потеряются: он перебил бота,
        // а его реплика не попадёт в накопление.
        if (state == BotState::GENERATING) {
            if (vad_result == 1) {
                if (barge_in_start_ms == 0.0) {
                    barge_in_start_ms = current_time;
                }
                double barge_duration_ms = (current_time - barge_in_start_ms) * 1000.0;
                if (barge_duration_ms >= static_cast<double>(params.interrupt_ms)) {
                    g_interrupt_reason.store(InterruptReason::VAD_SPEECH);
                    g_bot_state.store(BotState::INTERRUPTED);
                    // Запоминаем момент ПЕРВОГО VAD-хита до обнуления: порог
                    // срабатывает на interrupt_ms позже, и при
                    // speech_start_ms = current_time первые ~100–150 мс речи
                    // выпадали из сегмента (съеденный первый слог).
                    const double barge_speech_start =
                        (barge_in_start_ms > 0.0) ? barge_in_start_ms : current_time;
                    barge_in_start_ms = 0.0;

                    // Захватываем речь с момента barge-in. speech_active = true —
                    // следующий же тик продолжит накопление через 20.9–20.11.
                    // WHY: если речь УЖЕ шла (20.13 отправил текст посреди
                    // фразы и main вошёл в GENERATING), отматывать
                    // speech_start_ms к моменту barge-in нельзя — аудио между
                    // старым началом фразы и barge-in выпадало из сегмента.
                    const bool speech_was_active = speech_active;
                    speech_active = true;
                    g_speech_active.store(true);
                    if (!speech_was_active) {
                        speech_start_ms = barge_speech_start;
                    }
                    last_speech_end_ms = current_time;

                    if (g_verbose_mode.load()) {
                        fprintf(stderr, "[AudioInput] Barge-in: %.0f мс речи, "
                                "захват начат\n", barge_duration_ms);
                    }
                }
            } else {
                barge_in_start_ms = 0.0;
            }
            // WHY: фраза, начатая во время генерации (barge-in или мягкий
            // лимит 20.13), закончилась vad=2. Раньше выход здесь оставлял
            // speech_active залпшим со старым speech_start_ms: следующий
            // vad=2 транскрибировал 30-секундный хвост кольцевого буфера
            // (эхо прерванного ответа) — бот отвечал сам себе, а реплика
            // пользователя терялась. Пропускаем управление ниже: 20.11
            // закроет сегмент и сохранит фразу в любом состоянии.
            if (!(vad_result == 2 && speech_active)) {
                continue;
            }
        }

        barge_in_start_ms = 0.0;

        // WHY: не-IDLE пропускается, КРОМЕ закрытия сегмента (vad=2 при
        // активной речи): сегмент обязан завершиться в любом состоянии,
        // иначе speech_active залипает до следующей фразы (самодиалог).
        if (state != BotState::IDLE &&
            !(vad_result == 2 && speech_active)) continue;

        // --- 20.9. Начало речи ---
        if (vad_result == 1 && !speech_active) {
            speech_active = true;
            g_speech_active.store(true);
            speech_start_ms = current_time;
            std::string dummy;
            allow_xtts_file(dummy, 0);
            // WHY: warmup-транскрипция отсюда УБРАНА. Она блокировала
            // аудио-поток на 0.3–1 с при КАЖДОМ старте речи (слепота VAD)
            // и отравляла контекст Whisper галлюцинациями тишины.
            // Прогрев теперь однократный, при старте (22.7.1).
            if (g_verbose_mode.load()) {
                fprintf(stderr, "[AudioInput] Начало речи (%.3f)\n", current_time);
            }
        }

        // --- 20.10. Аварийное сегментирование длинной речи ---
        // Если речь идёт > max_segment_ms — режем и отправляем накопленное.
        // И6: захват идёт от speech_start_ms (capture_ms_for_segment),
        //     а не фиксированный voice_ms. Потолок — MAX_SEGMENT_MS.
        if (speech_active && (vad_result == 0 || vad_result == 1)) {
            // WHY: current_time и speech_start_ms — в СЕКУНДАХ
            // (get_current_time_ms, 5.14), а max_segment_ms — в
            // миллисекундах. Без перевода порог «30000 мс» срабатывал бы
            // только через 30000 секунд: аварийное сегментирование (И6)
            // фактически никогда не включалось, и начало речи длиннее
            // 30 с терялось (размер кольцевого буфера audio_async).
            double speech_duration_ms = (current_time - speech_start_ms) * 1000.0;

            if (speech_duration_ms > max_segment_ms) {
                std::vector<float> pcmf32_seg;
                int capture_ms = capture_ms_for_segment(speech_start_ms, current_time);
                audio_ref.get(capture_ms, pcmf32_seg);
                if (!pcmf32_seg.empty()) {
                    float prob = 0.0f;
                    float no_speech = 0.0f;
                    int64_t t_ms = 0;
                    std::string whisper_prompt_copy;
                    {
                        std::lock_guard<std::mutex> lock(g_whisper_prompt_mutex);
                        whisper_prompt_copy = g_whisper_prompt;
                    }
                    std::string seg_text = transcribe(ctx_wsp, params,
                        pcmf32_seg, whisper_prompt_copy, prob, no_speech, t_ms,
                        params.translate);
                    trim(seg_text);
                    if (!seg_text.empty() && !is_hallucination(seg_text) &&
                        no_speech < 0.6f && !g_force_vad_reset.load()) {
                        bool is_duplicate = false;
                        {
                            std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                            // WHY: строгая проверка (15.4) — дубликат только
                            // при полном совпадении с хвостом, не по префиксу.
                            is_duplicate = is_duplicate_segment(g_accumulated_text, seg_text);
                        }
                        if (!is_duplicate) {
                            std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                            if (!g_accumulated_text.empty()) g_accumulated_text += " ";
                            g_accumulated_text += seg_text;
                            note_transcription(seg_text);
                        }
                    }
                }
                speech_start_ms = current_time;
            }
        }

        // --- 20.11. Конец речи ---
        // И6: захват идёт от speech_start_ms (capture_ms_for_segment),
        //     а не фиксированный voice_ms. Если 20.10 уже отправил
        //     [0, 30с], speech_start_ms обновлён — 20.11 возьмёт только
        //     хвост [30с, ...], без дубликата.
        if (vad_result == 2 && speech_active) {
            speech_active = false;
            g_speech_active.store(false);
            double speech_len = current_time - speech_start_ms;
            last_speech_end_ms = current_time;

            if (speech_len > 0.5) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));

                std::vector<float> pcmf32_full;
                int capture_ms = capture_ms_for_segment(speech_start_ms, current_time);
                audio_ref.get(capture_ms, pcmf32_full);

                const int padding = (WHISPER_SAMPLE_RATE * 300) / 1000;
                pcmf32_full.insert(pcmf32_full.end(), padding, 0.0f);

                if (!pcmf32_full.empty()) {
                    float prob = 0.0f;
                    float no_speech = 0.0f;
                    int64_t t_ms = 0;
                    std::string whisper_prompt_copy;
                    {
                        std::lock_guard<std::mutex> lock(g_whisper_prompt_mutex);
                        whisper_prompt_copy = g_whisper_prompt;
                    }
                    std::string text = transcribe(ctx_wsp, params, pcmf32_full,
                        whisper_prompt_copy, prob, no_speech, t_ms, params.translate);
                    trim(text);
                    if (!text.empty() && !is_hallucination(text) && no_speech < 0.6f) {
                        std::string text_lower = LowerCase(text);
                        bool command_like = looks_like_command(text_lower);
                        bool short_reply = is_short_valid_reply(text_lower);
                        // WHY: «спасибо»/«thanks» — whitelist коротких
                        // ответов, но на тишине (no_speech высокий) это
                        // самая частая галлюцинация Whisper. На живой речи
                        // «спасибо» проходит, на тишине — режется.
                        // Команды не трогаем: их надо слышать всегда.
                        if (short_reply && !command_like &&
                            no_speech >= 0.5f) {
                            if (g_verbose_mode.load()) {
                                fprintf(stderr,
                                    "[Whisper] Отброшен короткий ответ на "
                                    "тишине (no_speech=%.2f): '%s'\n",
                                    no_speech, text.c_str());
                            }
                            text.clear();
                            short_reply = false;
                        }
                        // WHY: фильтр смягчён. Раньше порог был utf8_length < 5 —
                        // это отбрасывало "ну-ка" (5 символов, на грани), "ага" (3),
                        // "эх" (2), "ох" (2). Теперь порог < 3 — остаются даже
                        // односложные "а", "о", "у". Дополнительно проверяем: если
                        // в тексте есть хотя бы одна БУКВА (не только пунктуация/цифры),
                        // оставляем — это защита от мусора типа "..." или "123".
                        // speech_len > 2.0 оставлен: совсем короткие шумы (< 2 сек)
                        // всё ещё фильтруются, чтобы не спамить LLaMA.
                        bool has_letter = false;
                        for (size_t ci = 0; ci < text_lower.size(); ) {
                            unsigned char c = static_cast<unsigned char>(text_lower[ci]);
                            size_t step = 1;
                            if ((c & 0xE0) == 0xC0) step = 2;
                            else if ((c & 0xF0) == 0xE0) step = 3;
                            else if ((c & 0xF8) == 0xF0) step = 4;
                            if (step == 1 && std::isalpha(c)) { has_letter = true; break; }
                            if (step >= 2) {
                                // Кириллица (D0/D1) и латиница расширения — буквы
                                if (c == 0xD0 || c == 0xD1 || c == 0xC3 || c == 0xC2) {
                                    has_letter = true; break;
                                }
                            }
                            ci += step;
                        }
                        if (!command_like && !short_reply &&
                            speech_len > 2.0 && utf8_length(text) < 3 && !has_letter) {
                            if (g_verbose_mode.load()) {
                                fprintf(stderr, "[Whisper] Отброшено: %.1f сек речи, "
                                                "транскрипция '%s' (%d символов, нет букв)\n",
                                        speech_len, text.c_str(), utf8_length(text));
                            }
                            text = "";
                        } else if ((command_like || short_reply) && g_verbose_mode.load()) {
                            fprintf(stderr, "[Whisper] Оставлено: '%s' (%s)\n",
                                    text.c_str(),
                                    command_like ? "команда" : "короткий ответ");
                        } else if (short_reply && g_verbose_mode.load()) {
                            // WHY: отдельная ветка для коротких валидных — чтобы в логе
                            // было видно, что whitelist сработал. Без этого "ага" молча
                            // проходит, и непонятно, почему ассистент отреагировал.
                            fprintf(stderr, "[Whisper] Короткий валидный: '%s'\n",
                                    text.c_str());
                        }
                    }
                    if (!text.empty() && !g_force_vad_reset.load()) {
                        bool is_duplicate = false;
                        {
                            std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                            // WHY: строгая проверка (15.4) — дубликат только
                            // при полном совпадении с хвостом, не по префиксу.
                            is_duplicate = is_duplicate_segment(g_accumulated_text, text);
                        }
                        if (!is_duplicate) {
                            {
                                std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                                if (!g_accumulated_text.empty()) g_accumulated_text += " ";
                                g_accumulated_text += text;
                                note_transcription(text);
                            }
                            {
                                std::lock_guard<std::mutex> lock(g_display_mutex);
                                g_display_text = text;
                            }
                            if (g_verbose_mode.load()) {
                                fprintf(stderr, "[AudioInput] Сегмент: '%s'\n",
                                        text.c_str());
                            }
                        }
                    }
                }
            }
            speech_start_ms = 0.0;
        }

        // --- 20.12. Тишина — проверка таймаута ---
        if (!speech_active) {
            double silence_ms = (current_time - last_speech_end_ms) * 1000.0;
            if (silence_ms > silence_timeout_ms) {
                std::string acc;
                {
                    std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                    acc = g_accumulated_text;
                }
                bool should_continue = false;
                if (params.auto_continue && !g_command_in_progress.load()) {
                    std::lock_guard<std::mutex> lock(g_saved_generation_mutex);
                    double time_since_interrupt =
                        (current_time - g_saved_timestamp) * 1000.0;
                    if (g_saved_was_interrupted &&
                        acc.empty() &&
                        time_since_interrupt < params.continue_max_ms) {
                        should_continue = true;
                    }
                }
                if (should_continue) {
                    g_pending_continue_request.store(true);
                    last_speech_end_ms = current_time;
                    // WHY: g_saved_was_interrupted здесь НЕ сбрасываем — это
                    // признак «снимок валиден», его потребляет 23.1. Раньше
                    // сброс стоял в audio-потоке: 23.1 опрашивает флаг раз в
                    // 20 мс, а сброс шёл через микросекунды — 23.1 почти
                    // всегда видел false, и auto-continue не срабатывал.
                    if (g_verbose_mode.load()) {
                        fprintf(stderr, "[AudioInput] Автопродолжение\n");
                    }
                }
                else if (!acc.empty() && !g_pending_llm_request.load() &&
                         !g_force_vad_reset.load()) {
                    // WHY: пользователь заговорил — отменяем запрошенный
                    // ранее auto-continue. Иначе 23.1 восстановит снимок,
                    // реплика будет потеряна, а E3 не закроет turn.
                    g_pending_continue_request.store(false);
                    {
                        std::lock_guard<std::mutex> lock(g_pending_llm_mutex);
                        g_pending_llm_text = acc;
                        g_pending_llm_request.store(true);
                    }
                    {
                        std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                        g_accumulated_text.clear();
                    }
                    last_speech_end_ms = current_time;
                    if (g_verbose_mode.load()) {
                        fprintf(stderr, "[AudioInput] Отправка %zu символов в LLaMA\n",
                                acc.size());
                    }
                }
            }
        }
        // --- 20.13. Мягкий лимит токенов (по символам, ×3) ---
        // ВЫНЕСЕНО из if (!speech_active): при активной речи текст тоже
        // должен отправляться по достижении порога. Иначе длинные
        // высказывания копятся в g_accumulated_text и не видны в консоли
        // до тех пор, пока пользователь не замолчит.
        // Безопасность: блок не зависит от speech_active; проверка
        // !g_pending_llm_request.load() предотвращает перезапись
        // ещё не обработанного запроса основным циклом.
        {
            std::string snapshot;
            {
                std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                if (!g_accumulated_text.empty() &&
                    !g_pending_llm_request.load()) {
                    snapshot = g_accumulated_text;
                }
            }
            const int soft_limit_chars =
                g_soft_limit_tokens.load() * 3;
            if (!snapshot.empty() &&
                static_cast<int>(snapshot.size()) >= soft_limit_chars &&
                !g_reset_in_progress.load() &&
                !g_force_vad_reset.load()) {
                std::string to_send;
                {
                    std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
                    to_send = g_accumulated_text;
                    g_accumulated_text.clear();
                }
                {
                    std::lock_guard<std::mutex> lock(g_pending_llm_mutex);
                    g_pending_llm_text = to_send;
                    g_pending_llm_request.store(true);
                }
                last_speech_end_ms = current_time;
                if (g_verbose_mode.load()) {
                    fprintf(stderr,
                        "[AudioInput] Мягкий лимит: отправка %zu символов "
                        "(speech_active=%d)\n",
                        to_send.size(), (int)speech_active);
                }
            }
        }
    }

    g_audio_thread_running.store(false);
    g_speech_active.store(false);
    if (g_verbose_mode.load()) {
        fprintf(stderr, "[AudioInput] Поток остановлен\n");
    }
}


// ============================================================================
// 21. ПОТОКИ ВВОДА И ГОРЯЧИХ КЛАВИШ
// ============================================================================
// Назначение:
//   input_thread_func      — читает stdin построчно, кладёт в input_queue.
//   keyboard_shortcut_func — опрашивает GetAsyncKeyState (Windows) для
//                            Ctrl+Space / Ctrl+Right / Ctrl+Delete / Ctrl+R /
//                            Alt (push-to-talk).
//
// Инварианты:
//   • input_thread_func: пустые строки не кладутся в очередь.
//   • keyboard_shortcut_func: обрабатывает нажатие «фронтом» (edge),
//     а не «уровнем» — чтобы не срабатывало каждый тик.
//   • Alt (push-to-talk) очищается при отпускании, чтобы не залипал.
//   • F5: input_thread может висеть в readline (getwchar/getline).
//     keyboard_input_running проверяется только между вызовами readline.
//     Это известное ограничение: для полного shutdown нужно нажать Enter.
//     Не баг, не трогаем.
// Используется: 22.33 (запуск потоков).

// --- 21.1. Чтение клавиатуры ---
void input_thread_func() {
    std::string line;
    std::string buffer;
    bool found_another_line = true;
    while (keyboard_input_running.load()) {
        buffer.clear();
        do {
            if (!keyboard_input_running.load()) break;
            found_another_line = console::readline(line, true);
            if (!found_another_line) break;
            buffer += line;
            if (!line.empty() && line.back() == '\n') break;
        } while (found_another_line);

        if (console::is_eof()) {
            g_shutting_down.store(true);
            keyboard_input_running.store(false);
            break;
        }

        trim(buffer);
        if (!buffer.empty()) {
            std::lock_guard<std::mutex> lock(input_mutex);
            input_queue.push(buffer);
        }
    }
}


// --- 21.2. Проверка фокуса консоли (Windows) ---
// На POSIX всегда true — фокус не отслеживаем.
bool IsConsoleWindowFocused() {
#ifdef _WIN32
    HWND console_window = GetConsoleWindow();
    if (console_window == NULL) return false;
    HWND foreground_window = GetForegroundWindow();
    if (foreground_window == NULL) return false;
    return (console_window == foreground_window);
#else
    return true;
#endif
}


// --- 21.3. Горячие клавиши ---
// Windows: опрос GetAsyncKeyState. POSIX: заглушка (только sleep).
void keyboard_shortcut_func(const whisper_params& params) {
#ifdef _WIN32
    bool b_ctr_space_processed = false;
    bool b_ctr_right_processed = false;
    bool b_ctr_delete_processed = false;
    bool b_ctr_r_processed = false;
    bool b_ctr_space_prev = false;
    bool b_ctr_right_prev = false;
    bool b_ctr_delete_prev = false;
    bool b_ctr_r_prev = false;
    bool b_ctr_space = false;
    bool b_ctr_right = false;
    bool b_ctr_delete = false;
    bool b_ctr_r = false;
    bool b_alt = false;
    bool b_alt_prev = false;
    bool isFocused = false;

    {
        std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
        g_hotkey_pressed = "";
    }

    while (g_shortcut_thread_running.load()) {
        isFocused = IsConsoleWindowFocused();
        if (isFocused) {
            b_ctr_space = (GetAsyncKeyState(VK_CONTROL) & 0x8000) &&
                          (GetAsyncKeyState(VK_SPACE) & 0x8000);
            b_ctr_right = (GetAsyncKeyState(VK_CONTROL) & 0x8000) &&
                          (GetAsyncKeyState(VK_RIGHT) & 0x8000);
            b_ctr_delete = (GetAsyncKeyState(VK_CONTROL) & 0x8000) &&
                           (GetAsyncKeyState(VK_DELETE) & 0x8000);
            b_ctr_r = (GetAsyncKeyState(VK_CONTROL) & 0x8000) &&
                      (GetAsyncKeyState('R') & 0x8000);
            b_alt = GetAsyncKeyState(VK_MENU) & 0x8000;

            // --- Push-to-talk ---
            // Alt нажат: ставим "Alt" (если ещё не стоит). Alt отпущен:
            // обязательно очищаем, иначе режим «залипает» — после первого
            // нажатия audio-поток будет считать, что Alt всё ещё зажат.
            if (params.push_to_talk) {
                if (b_alt) {
                    std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                    if (g_hotkey_pressed.empty() || g_hotkey_pressed == "Alt") {
                        g_hotkey_pressed = "Alt";
                    }
                } else if (b_alt_prev && !b_alt) {
                    std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                    if (g_hotkey_pressed == "Alt") g_hotkey_pressed = "";
                }
                b_alt_prev = b_alt;

                if (b_alt) {
                    b_ctr_space_prev = b_ctr_space;
                    b_ctr_right_prev = b_ctr_right;
                    b_ctr_delete_prev = b_ctr_delete;
                    b_ctr_r_prev = b_ctr_r;
                    std::this_thread::sleep_for(std::chrono::milliseconds(INTERRUPT_CHECK_MS));
                    continue;
                }
            }

            if (b_ctr_space && !b_ctr_space_prev && !b_ctr_space_processed) {
                {
                    std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                    if (g_hotkey_pressed.empty()) g_hotkey_pressed = "Ctrl+Space";
                }
                b_ctr_space_processed = true;
            }
            else if (!b_ctr_space && b_ctr_space_prev && b_ctr_space_processed) {
                b_ctr_space_processed = false;
                std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                if (g_hotkey_pressed == "Ctrl+Space") g_hotkey_pressed = "";
            }

            if (b_ctr_right && !b_ctr_right_prev && !b_ctr_right_processed) {
                {
                    std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                    if (g_hotkey_pressed.empty()) g_hotkey_pressed = "Ctrl+Right";
                }
                b_ctr_right_processed = true;
            }
            else if (!b_ctr_right && b_ctr_right_prev && b_ctr_right_processed) {
                b_ctr_right_processed = false;
                std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                if (g_hotkey_pressed == "Ctrl+Right") g_hotkey_pressed = "";
            }

            if (b_ctr_delete && !b_ctr_delete_prev && !b_ctr_delete_processed) {
                {
                    std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                    if (g_hotkey_pressed.empty()) g_hotkey_pressed = "Ctrl+Delete";
                }
                b_ctr_delete_processed = true;
            }
            else if (!b_ctr_delete && b_ctr_delete_prev && b_ctr_delete_processed) {
                b_ctr_delete_processed = false;
                std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                if (g_hotkey_pressed == "Ctrl+Delete") g_hotkey_pressed = "";
            }

            if (b_ctr_r && !b_ctr_r_prev && !b_ctr_r_processed) {
                {
                    std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                    if (g_hotkey_pressed.empty()) g_hotkey_pressed = "Ctrl+R";
                }
                b_ctr_r_processed = true;
            }
            else if (!b_ctr_r && b_ctr_r_prev && b_ctr_r_processed) {
                b_ctr_r_processed = false;
                std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                if (g_hotkey_pressed == "Ctrl+R") g_hotkey_pressed = "";
            }

            b_ctr_space_prev = b_ctr_space;
            b_ctr_right_prev = b_ctr_right;
            b_ctr_delete_prev = b_ctr_delete;
            b_ctr_r_prev = b_ctr_r;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(INTERRUPT_CHECK_MS));
    }
#else
    while (g_shortcut_thread_running.load())
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
#endif
}


// ============================================================================
// 22. ОСНОВНАЯ ФУНКЦИЯ RUN() — ИНИЦИАЛИЗАЦИЯ
// ============================================================================
// Назначение: точка входа приложения. Настраивает Whisper, LLaMA, аудио,
//   запускает фоновые потоки, входит в основной цикл обработки реплик.
//
// Ключевые инварианты:
//   • Системный промпт токенизируется ОДИН РАЗ (22.22).
//   • Каждый ход в 23.15 добавляет ТОЛЬКО user turn + bot prefix.
//   • BOS добавляется через ensure_bos_in_prompt — универсально для всех
//     пресетов.
//   • n_keep = max(512, prompt_size + 64), ограничение ctx/2.
//   • Сэмплеры: smpl (temp), smpl_high_temp (temp=2.0, антипромпты,
//     loop detection), smpl_regen (temp+0.5f, regen).
//   • Личность — только в --prompt-file. Код не знает про пол и характер.
//   • Few-shot примеров диалога нет: формат задаёт ChatML-пресет.
//   • <|eot_id|> декодируется в KV через close_assistant_turn (E1, 22.35)
//     при нормальном завершении генерации (23.17, E2), при barge-in без
//     auto-continue (23.14, E3), после iSWA-truncate (23.16.5, E4),
//     после delete-отката (23.13, D3). Инвариант И2.
// Используется: 25 (wmain/main).

int run(int argc, char** argv) {
    whisper_params params;
    int input_tokens_count = 0;
    // double: статистика от get_current_time_ms() (double), без warning'ов.
    double llama_time_input = 0.0;
    double llama_time_output = 0.0;
    llama_sampler* smpl = nullptr;
    llama_sampler* smpl_high_temp = nullptr;
    llama_sampler* smpl_regen = nullptr;

    // --- 22.1. Парсинг аргументов ---
    if (whisper_params_parse(argc, argv, params) == false) {
        return 1;
    }
    if (params.language != "auto" &&
        whisper_lang_id(params.language.c_str()) == -1) {
        fprintf(stderr, "error: unknown language '%s'\n",
                params.language.c_str());
        whisper_print_usage(argc, argv, params);
        return 1;
    }

    // --- 22.2. Автонастройка параметров от ctx_size ---
    {
        if (params.ctx_size < 2048) params.ctx_size = 2048;

        if (params.auto_n_predict) {
            params.n_predict = params.ctx_size / 16;
            if (params.n_predict < 256) params.n_predict = 256;
            if (params.n_predict > 1024) params.n_predict = 1024;
        }
        if (params.auto_batch_size) {
            params.batch_size = params.ctx_size / 8;
            if (params.batch_size < 128) params.batch_size = 128;
            if (params.batch_size > 2048) params.batch_size = 2048;
        }
        if (params.auto_min_tokens) {
            params.min_tokens = std::max(20, params.ctx_size / 256);
        }

        if (params.verbose) {
            fprintf(stderr, "[Auto] n_predict=%d, batch_size=%d, "
                    "min_tokens=%d, n_keep=%s, "
                    "cache_k='%s', cache_v='%s'\n",
                    params.n_predict, params.batch_size, params.min_tokens,
                    params.auto_n_keep ? "auto" : std::to_string(params.n_keep).c_str(),
                    params.cache_type_k.empty() ? "f16(default)" : params.cache_type_k.c_str(),
                    params.cache_type_v.empty() ? "f16(default)" : params.cache_type_v.c_str());
        }
    }

    // --- 22.3. Валидация cache_type при K-shift ---
    // На CUDA кэш Q8_0/Q4_0/... не поддерживает сдвиг — включаем
    // hard-truncate вместо K-shift.
    bool k_shift_enabled = true;
    if (!params.cache_type_k.empty() || !params.cache_type_v.empty()) {
        auto is_shift_incompatible = [](const std::string& s) {
            if (s.empty()) return false;
            std::string low = s;
            std::transform(low.begin(), low.end(), low.begin(),
                           [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
            return low == "q8_0" || low == "q4_0" || low == "q4_1" ||
                   low == "q5_0" || low == "q5_1";
        };
        if (is_shift_incompatible(params.cache_type_k) ||
            is_shift_incompatible(params.cache_type_v)) {
            if (params.verbose) {
                fprintf(stderr, "[KShift] cache-type-k='%s', cache-type-v='%s' "
                        "несовместимы с K-shift на CUDA. "
                        "Включаю hard-truncate вместо K-shift.\n",
                        params.cache_type_k.c_str(),
                        params.cache_type_v.c_str());
            }
            k_shift_enabled = false;
        }
    }

    // --- 22.4. Fallback-промпт (если --prompt-file не задан) ---
    // Минимальная нейтральная заглушка. Пол, характер, стиль — только
    // в --prompt-file. Если файл не открылся, пользователь получил
    // «просто ассистента», а не «Эмму без характера».
    // B2: fallback содержит правило про дату/время (8.1), чтобы
    // динамическая справка (23.15) использовалась, а не угадывалась.
    if (params.prompt.empty()) {
        fprintf(stderr,
            "\033[33m"
            "Warning: --prompt-file not provided or not loaded. "
            "Using built-in fallback prompt.\n"
            "\033[0m");

        const bool en = (params.language == "en");
        params.prompt = en ? k_fallback_persona_en : k_fallback_persona_ru;
    }

    // --- 22.5. Начальное значение семафора XTTS ---
    {
        std::string control_path;
        allow_xtts_file(control_path, 1);
    }

    // --- 22.6. Подмена логгера Whisper ---
    whisper_log_set(whisper_log_filtered, nullptr);

    // --- 22.7. Инициализация Whisper ---
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = params.use_gpu;
    cparams.flash_attn = params.flash_attn;
    struct whisper_context* ctx_wsp =
        whisper_init_from_file_with_params(params.model_wsp.c_str(), cparams);
    if (!ctx_wsp) {
        fprintf(stderr, "Failed to load whisper model: %s\n",
                params.model_wsp.c_str());
        return 1;
    }

    // --- 22.7.1. Однократный прогрев Whisper ---
    // WHY: первый whisper_full инициализирует CUDA-ядра и буферы (0.3–1 с).
    // Раньше эта цена платилась при КАЖДОМ старте речи (warmup в 20.9),
    // блокируя аудио-поток и записывая галлюцинации тишины в prompt_past.
    // Теперь платим один раз при запуске: 1 с тишины, без prompt,
    // результат игнорируется. При no_context = true (патч 2) контекст
    // не отравляется даже теоретически.
    {
        printf("%s : прогрев Whisper (однократно)...\n", __func__);
        std::vector<float> warmup_pcm(WHISPER_SAMPLE_RATE, 0.0f);
        float warmup_prob = 0.0f;
        float warmup_no_speech = 0.0f;
        int64_t warmup_t_ms = 0;
        (void)transcribe(ctx_wsp, params, warmup_pcm, "",
                        warmup_prob, warmup_no_speech, warmup_t_ms, false);
        if (params.verbose) {
            fprintf(stderr, "[Whisper] Прогрев завершён за %lld мс\n",
                    (long long)warmup_t_ms);
        }
    }

    // --- 22.8. Инициализация LLaMA ---
    llama_backend_init();
    // WHY: NUMA-оптимизация для multi-socket систем (2×Xeon/EPYC).
    // На одно-сокетных системах (обычные Ryzen/Core) не влияет.
    // Распределяет RAM-страницы между NUMA-узлами, чтобы каждый CPU-сокет
    // читал веса из локальной RAM (задержка 80 ns vs 140 ns через QPI).
    // Прирост: 10-25% на 2-сокетных системах.
    #ifdef GGML_USE_NUMA
    llama_numa_init(GGML_NUMA_STRATEGY_DISTRIBUTE);
    if (params.verbose) {
        fprintf(stderr, "[NUMA] DISTRIBUTE strategy enabled\n");
    }
    #endif
    // Фильтр логов: пропускаем только ошибки. Убирает из консоли
    // llama_model_loader, sched_reserve, print_info, sched_graph_realloc.
    llama_log_set([](ggml_log_level level, const char * text, void * /*ud*/) {
        if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);

    auto lmparams = llama_model_default_params();
    if (!params.use_gpu) {
        lmparams.n_gpu_layers = 0;
    } else {
        lmparams.n_gpu_layers = params.n_gpu_layers;
    }
    lmparams.main_gpu = params.main_gpu;
    // WHY: поддержка всех split modes из llama.h. "row" и "tensor" дают
    // +10-20% скорости на multi-GPU системах с NVLink/PCIe 4.0.
    if (params.split_mode == "layer")
        lmparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
    else if (params.split_mode == "row")
        lmparams.split_mode = LLAMA_SPLIT_MODE_ROW;
    else if (params.split_mode == "tensor")
        lmparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    else
        lmparams.split_mode = LLAMA_SPLIT_MODE_NONE;
    lmparams.tensor_split = params.tensor_split.empty()
        ? nullptr : params.tensor_split.data();

    struct llama_model* model_llama =
        llama_model_load_from_file(params.model_llama.c_str(), lmparams);
    if (!model_llama) {
        fprintf(stderr, "Failed to load llama model: %s\n",
                params.model_llama.c_str());
        whisper_free(ctx_wsp);
        llama_backend_free();
        return 1;
    }
    params.tensor_split.clear();

    const llama_vocab* vocab_llama = llama_model_get_vocab(model_llama);
    bool add_bos_token = llama_vocab_get_add_bos(vocab_llama);

    llama_context_params lcparams = llama_context_default_params();
    lcparams.n_ctx = params.ctx_size;
    lcparams.n_batch = params.batch_size;
    lcparams.n_ubatch = std::min(params.batch_size, 512);
    if (params.verbose) {
        fprintf(stdout, "n_ctx %d, n_batch %d, n_ubatch %d\n",
                lcparams.n_ctx, lcparams.n_batch, lcparams.n_ubatch);
    }
    lcparams.n_threads = params.n_threads;

    if (params.flash_attn_disable) {
        lcparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (params.verbose) fprintf(stderr, "[FA] DISABLED (--no-flash-attn)\n");
    } else if (params.flash_attn) {
        lcparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (params.verbose) fprintf(stderr, "[FA] ENABLED (--flash-attn)\n");
    } else {
        lcparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (params.verbose) fprintf(stderr, "[FA] DISABLED (default)\n");
    }

    if (!params.cache_type_k.empty()) {
        lcparams.type_k = parse_cache_type_str(params.cache_type_k);
    }
    if (!params.cache_type_v.empty()) {
        lcparams.type_v = parse_cache_type_str(params.cache_type_v);
    }

    struct llama_context* ctx_llama = llama_init_from_model(model_llama, lcparams);
    if (!ctx_llama) {
        fprintf(stderr, "error: failed to initialize llama context\n");
        llama_model_free(model_llama);
        whisper_free(ctx_wsp);
        llama_backend_free();
        return 1;
    }

    g_ctx_llama_atomic.store(ctx_llama);

    // --- 22.9. Проверка мультиязычности Whisper ---
    {
        fprintf(stderr, "\n");
        if (!whisper_is_multilingual(ctx_wsp)) {
            if (params.language != "en") {
                params.language = "en";
                fprintf(stderr, "%s: WARNING: model is not multilingual, using English\n", __func__);
            }
        }
        fprintf(stderr, "%s : processing, %d threads, lang = %s\n",
                __func__, params.n_threads, params.language.c_str());
        fprintf(stderr, "\n");
    }

    // --- 22.10. Инициализация аудио-захвата ---
    // И5: буфер AUDIO_BUFFER_MS (30 с), а не 15 с. Иначе при аварийном
    // сегментировании (20.10) накопленный сегмент физически не помещается
    // в кольцевой буфер, и начало длинной речи теряется.
    audio_async audio(AUDIO_BUFFER_MS);
    if (!audio.init(params.capture_id, WHISPER_SAMPLE_RATE)) {
        fprintf(stderr, "%s: Ошибка инициализации аудиоустройства (ID: %d)\n",
                __func__, params.capture_id);
        llama_free(ctx_llama);
        llama_model_free(model_llama);
        whisper_free(ctx_wsp);
        llama_backend_free();
        return 1;
    }
    audio.resume();
    bool is_running = true;
    bool force_speak = false;
    const std::string chat_symb = DEFAULT_CHAT_SYMB;

    // --- 22.11. Промпт LLaMA (базовый) ---
    std::string prompt_llama = params.prompt;

    // --- 22.12. Whisper-промпт (языкозависимый) ---
    // В режиме auto не подсказываем Whisper имена и язык диалога:
    // иначе prompt может смещать автоматическое распознавание в сторону русского.
    {
        std::lock_guard<std::mutex> lock(g_whisper_prompt_mutex);

        if (params.language == "auto") {
            g_whisper_prompt.clear();
        } else {
            std::string tmpl = (params.language == "en")
                ? k_whisper_prompt_en
                : k_whisper_prompt_ru;

            g_whisper_prompt = string_replace_all(tmpl, "{0}", params.person);
            g_whisper_prompt = string_replace_all(
                g_whisper_prompt, "{1}", params.bot_name);
        }
    }
    if (params.verbose) {
        std::string wp;
        {
            std::lock_guard<std::mutex> lock(g_whisper_prompt_mutex);
            wp = g_whisper_prompt;
        }
        fprintf(stderr, "[Whisper] Prompt (initial_prompt for bias): '%s'\n",
                wp.c_str());
    }

    // --- 22.13. Загрузка instruct-пресета ---
    if (!params.instruct_preset.empty()) {
        try {
            std::string filename = "instruct_presets/" + params.instruct_preset + ".json";
            nlohmann::json jsonData;
            std::ifstream jsonFile(filename);
            if (jsonFile.is_open()) {
                jsonFile >> jsonData;
                jsonFile.close();
                for (auto& [key, value] : jsonData.items()) {
                    std::string clean_key = normalize_json_key(key);
                    std::string val;
                    try {
                        val = value.get<std::string>();
                    }
                    catch (const std::exception&) {
                        // WHY: «stop_sequence»: 123 раньше пропадал молча —
                        // turn'ы не закрывались, дебаг пресета занимал часы.
                        fprintf(stderr,
                            "[Instruct] Поле '%s' в пресете не строка — "
                            "пропущено\n", clean_key.c_str());
                        continue;
                    }
                    val = normalize_template_token(val);
                    params.instruct_preset_data[clean_key] = val;
                }
                if (params.verbose) {
                    fprintf(stderr, "\n[Instruct] Загружен пресет из %s:\n", filename.c_str());
                    for (const auto& [k, v] : params.instruct_preset_data) {
                        if (!v.empty()) {
                            std::string printable = v;
                            size_t pos = 0;
                            while ((pos = printable.find('\n', pos)) != std::string::npos) {
                                printable.replace(pos, 1, "\\n");
                                pos += 2;
                            }
                            fprintf(stderr, "  %s = '%s'\n", k.c_str(), printable.c_str());
                        }
                    }
                }
            }
            else {
                std::cout << "Warning: preset file '" << filename
                    << "' does not exist. Turning off instruct mode\n";
                params.instruct_preset = "";
            }
        }
        catch (const std::exception& e) {
            std::cerr << "Error parsing JSON: " << e.what() << std::endl;
            llama_free(ctx_llama);
            llama_model_free(model_llama);
            whisper_free(ctx_wsp);
            llama_backend_free();
            return 1;
        }
    }
    else {
        params.instruct_preset = "";
    }

    PresetDerived preset_d = build_preset_derived(params.instruct_preset_data);

    // --- 22.15. Ручная сборка из пресета ---
    if (params.verbose) {
        fprintf(stderr, "[ChatML] Ручная сборка из пресета '%s'.\n",
                params.instruct_preset.c_str());
    }

    // --- 22.16. Текущие значения ---
    // Персонаж один: current_* закреплены за значениями по умолчанию.
    // Команда call_default («верни Эмму») их не меняет — она только
    // пересобирает KV от базового промпта (вместе с --gender-hint).
    std::string default_bot_name = params.bot_name;
    std::string default_voice = params.xtts_voice;
    std::string default_prompt = prompt_llama;
    std::string current_bot_name = default_bot_name;
    std::string current_voice = default_voice;
    std::string current_prompt = default_prompt;

    // --- 22.18. Подстановка плейсхолдеров в основной промпт ---
    // Плейсхолдеры — только имена и служебные символы. Семантику
    // («кто есть кто», пол, роль) задаёт файл, а не код.
    prompt_llama = string_replace_all(prompt_llama, "{0}", params.person);
    prompt_llama = string_replace_all(prompt_llama, "{1}", default_bot_name);
    prompt_llama = string_replace_all(prompt_llama, "{4}", chat_symb);

    default_prompt = prompt_llama;
    current_prompt = default_prompt;

    // --- 22.19. Батч LLaMA ---
    llama_batch batch = llama_batch_init(params.batch_size, 0, 1);
    if (params.verbose) fprintf(stdout, "llama_n_ctx %d\n", llama_n_ctx(ctx_llama));

    // --- 22.20. Сэмплеры ---
    // Три цепочки:
    //   smpl            — обычная (temp = params.temp), конец — dist(seed).
    //   smpl_high_temp  — temp = 2.0, для антипромптов и loop detection.
    //   smpl_regen      — temp = params.temp + 0.5f, для regen.
    const float top_k = static_cast<float>(params.top_k);
    const float top_p = params.top_p;
    const float min_p = params.min_p;
    float temp = params.temp;
    // WHY: seed = 0 делает сэмплеры детерминированными: каждый
    // llama_sampler_reset (каждый ход и каждый regen) пересеивает
    // mt19937(0), и поток «случайности» всегда один и тот же. Первые
    // токены при похожем контексте повторяются, regen не отличается.
    // LLAMA_DEFAULT_SEED = случайный seed на каждый reset
    // (get_rng_seed в llama-sampler.cpp).
    const uint32_t seed = LLAMA_DEFAULT_SEED;
    const int32_t n_vocab = llama_vocab_n_tokens(vocab_llama);
    auto sparams = llama_sampler_chain_default_params();
    smpl = llama_sampler_chain_init(sparams);
    smpl_high_temp = llama_sampler_chain_init(sparams);
    smpl_regen = llama_sampler_chain_init(sparams);

    if (temp > 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_min_p(min_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            n_vocab,
            params.repeat_last_n,
            params.repeat_penalty,
            0.0f,
            0.0f));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_min_p(min_p, 1));
        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_penalties(
            n_vocab,
            params.repeat_last_n,
            params.repeat_penalty,
            0.0f,
            0.0f));
        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_temp(2.00f));
        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_dist(seed));

        // smpl_regen: temp = params.temp + 0.5f — для regen на один ход.
        llama_sampler_chain_add(smpl_regen, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(smpl_regen, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl_regen, llama_sampler_init_min_p(min_p, 1));
        llama_sampler_chain_add(smpl_regen, llama_sampler_init_penalties(
            n_vocab,
            params.repeat_last_n,
            params.repeat_penalty,
            0.0f,
            0.0f));
        llama_sampler_chain_add(smpl_regen, llama_sampler_init_temp(params.temp + 0.5f));
        llama_sampler_chain_add(smpl_regen, llama_sampler_init_dist(seed));
    }
    else {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        // WHY: smpl_high_temp обязан быть НЕПУСТОЙ цепочкой. Эскалация
        // (23.16.8.7 / 23.16.8.9 / 23.16.8.10) ставит temp_next != temp,
        // и 23.16.8.2 сэмплирует из smpl_high_temp. Пустая цепочка не
        // выбирает токен (selected остаётся -1) → assert в
        // llama_sampler_sample. При --temp 0 это падало на первом же
        // антипромпте или повторе. В greedy температура не имеет смысла,
        // поэтому дублируем greedy: эскалация становится безопасным no-op.
        llama_sampler_chain_add(smpl_high_temp, llama_sampler_init_greedy());
        // smpl_regen не инициализирован — при greedy regen бессмысленен.
        llama_sampler_free(smpl_regen);
        smpl_regen = nullptr;
    }

    // --- 22.21. ВЫЧИСЛЕНИЕ n_keep ---
    // n_keep = max(512, prompt_size + 64), ограничение ctx/2.
    int n_keep = params.n_keep + (add_bos_token ? 1 : 0);
    auto recalc_n_keep = [&](int prompt_tokens) {
        if (!params.auto_n_keep) {
            n_keep = params.n_keep + (add_bos_token ? 1 : 0);
            return;
        }
        int computed = std::max(N_KEEP_MIN, prompt_tokens + N_KEEP_SLACK);
        int cap = params.ctx_size / 2;
        if (computed > cap) computed = cap;
        params.n_keep = computed;
        n_keep = params.n_keep + (add_bos_token ? 1 : 0);
        if (params.verbose) {
            fprintf(stderr, "[Auto] n_keep=%d (prompt_size=%d, ctx=%d, cap=%d)\n",
                    params.n_keep, prompt_tokens, params.ctx_size, cap);
        }
    };
    // --- 22.22. НАЧАЛЬНАЯ ТОКЕНИЗАЦИЯ СИСТЕМНОГО ПРОМПТА ---
    // Добавляем гендерную подсказку в конец системного промпта.
    // Это обеспечивает "якорь" пола персонажа в защищённой зоне контекста
    // (в пределах n_keep), который не удаляется при переполнении.
    // Подсказка задаётся через --gender-hint в BAT-файле.
    if (!params.gender_hint.empty()) {
        prompt_llama += "\n\n[ВАЖНО: " + params.gender_hint + "]";
        prompt_llama += " Это правило действует всегда, во всех репликах. "
                        "Не меняй род и не упоминай это правило вслух.";
        // Синхронизируем default_prompt с обновлённым prompt_llama,
        // чтобы reset/call_default не теряли гендерную подсказку.
        default_prompt = prompt_llama;
        current_prompt = default_prompt;
    }
    std::vector<llama_token> embd_inp;
    {
        std::string updated_system_prompt = prompt_llama;
        auto append_part = [&](const std::string& part, bool parse_special) {
            if (part.empty()) return;
            std::vector<llama_token> part_tokens =
                llama_tokenize_ex(ctx_llama, part, /*add_special=*/false, parse_special);
            embd_inp.insert(embd_inp.end(), part_tokens.begin(), part_tokens.end());
        };
        append_part(preset_d.sys_prefix, true);
        append_part(updated_system_prompt, false);
        append_part(preset_d.sys_suffix, true);
        ensure_bos_in_prompt(embd_inp, ctx_llama, vocab_llama,
                             add_bos_token, preset_d);
    }

    // --- 22.22.1. Пересчёт n_keep по факту токенизации ---
    recalc_n_keep(static_cast<int>(embd_inp.size()));
    if (params.auto_n_keep &&
        static_cast<int>(embd_inp.size()) > params.n_keep) {
        fprintf(stderr, "[Auto] WARNING: system prompt (%zu) > n_keep (%d). "
                        "Будет обрезка в 22.23.\n",
                embd_inp.size(), params.n_keep);
    }

    // --- 22.23. Обрезка слишком большого промпта ---
    if (static_cast<int>(embd_inp.size()) > params.ctx_size - 512) {
        int keep = std::min(n_keep, static_cast<int>(embd_inp.size()));
        if (static_cast<int>(embd_inp.size()) > keep + 256) {
            embd_inp.erase(embd_inp.begin() + keep, embd_inp.end() - 256);
        }
        std::cerr << "[warn] Context trimmed: " << embd_inp.size()
                  << " tokens (ctx limit " << params.ctx_size << ")\n";
    }

    // --- 22.24. Загрузка сессии ---
    // WHY: размер embd_inp СЕЙЧАС — это свежий системный промпт (22.22).
    // Ниже 22.35.1 использует его, чтобы не декодировать <|eot_id|>
    // после сессии, состоящей из одного системного блока.
    const size_t fresh_sys_prompt_tokens = embd_inp.size();
    std::string path_session = params.path_session;
    std::vector<llama_token> session_tokens;
    bool session_loaded_ok = false;   // KV уже восстановлен из файла сессии
    if (!path_session.empty()) {
        fprintf(stderr, "%s: attempting to load saved session from %s\n",
                __func__, path_session.c_str());
        FILE* fp = std::fopen(path_session.c_str(), "rb");
        if (fp != NULL) {
            std::fclose(fp);
            session_tokens.resize(llama_n_ctx(ctx_llama));
            size_t n_token_count_out = 0;
            if (!llama_state_load_file(ctx_llama, path_session.c_str(),
                session_tokens.data(), session_tokens.size(), &n_token_count_out)) {
                fprintf(stderr, "%s: error: failed to load session file\n", __func__);
                session_tokens.clear();
            } else {
                session_tokens.resize(n_token_count_out);
                // WHY: сессия — это KV + токены ПРЕЖНЕГО диалога, включая
                // прежний системный промпт (персона, пол, --gender-hint,
                // пресет). Слепая загрузка оставляла в KV СТАРУЮ персону:
                // свежий промпт не декодировался (22.25 пропускает decode),
                // и бот «забывал», кто он. Хуже: n_keep пересчитан по
                // НОВОМУ промпту (22.22.1), а фактический системный блок в
                // KV — СТАРЫЙ, и при K-shift граница n_keep резала хвост
                // старого системного блока посреди диалога — род и
                // личность терялись динамически.
                // ФИЗИЧЕСКИЙ смысл: продолжать KV можно только если его
                // начало (системный блок) ПОТОКЕННО совпадает с тем, что
                // мы собираемся защищать n_keep'ом. Иначе сессию выбрасываем:
                // 22.25 честно декодирует свежий промпт — И1/И2 не страдают,
                // а 22.26 пересохранит файл сессии заново.
                bool session_prefix_ok =
                    (session_tokens.size() >= embd_inp.size());
                if (session_prefix_ok) {
                    for (size_t st_i = 0; st_i < embd_inp.size(); ++st_i) {
                        if (session_tokens[st_i] != embd_inp[st_i]) {
                            session_prefix_ok = false;
                            break;
                        }
                    }
                }
                if (session_prefix_ok) {
                    embd_inp.assign(session_tokens.begin(), session_tokens.end());
                    session_loaded_ok = true;   // сессия загружена вместе с KV
                } else {
                    fprintf(stderr,
                        "%s: session prompt mismatch — discarding session, "
                        "rebuilding context from current prompt\n",
                        __func__);
                    // embd_inp НЕ трогаем: в нём лежит свежий системный
                    // промпт (22.22). Пустой session_tokens заставит
                    // 22.26 выставить need_to_save_session = true.
                    session_tokens.clear();
                }
            }
        }
    }

    // --- 22.25. ПРОГРЕВ КОНТЕКСТА ---
    // llama_state_load_file УЖЕ восстановила KV вместе с токенами сессии.
    // Повторное декодирование embd_inp клало промпт в KV ВТОРОЙ РАЗ
    // (seq_pos_max = 2*n_past), и проверка [Sync] рвала каждый ход.
    // Декодируем только когда сессии нет.
    if (params.verbose) printf("\n");
    printf("%s : initializing - please wait ...\n", __func__);
    double llama_start_time = get_current_time_ms();
    int n_past = 0;
    if (session_loaded_ok) {
        n_past = static_cast<int>(embd_inp.size());
    }
    else {
        if (embd_inp.size() > static_cast<size_t>(params.batch_size)) {
            for (size_t offset = 0; offset < embd_inp.size();
                 offset += params.batch_size) {
                size_t chunk = std::min(
                    static_cast<size_t>(params.batch_size),
                    embd_inp.size() - offset);
                batch.n_tokens = static_cast<int>(chunk);
                for (size_t i = 0; i < chunk; ++i) {
                    batch.token[i] = embd_inp[offset + i];
                    batch.pos[i] = static_cast<int>(offset + i);
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i] =
                        ((offset + i) == embd_inp.size() - 1) ? 1 : 0;
                }
                if (llama_decode(ctx_llama, batch)) {
                    fprintf(stderr, "%s : failed to decode chunk at %zu\n",
                            __func__, offset);
                    llama_batch_free(batch);
                    llama_free(ctx_llama);
                    llama_model_free(model_llama);
                    whisper_free(ctx_wsp);
                    llama_backend_free();
                    return 1;
                }
            }
            n_past = static_cast<int>(embd_inp.size());
        }
        else {
            batch.n_tokens = static_cast<int>(embd_inp.size());
            for (int i = 0; i < batch.n_tokens; i++) {
                batch.token[i] = embd_inp[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i == batch.n_tokens - 1) ? 1 : 0;
            }
            if (llama_decode(ctx_llama, batch)) {
                fprintf(stderr, "%s : failed to decode\n", __func__);
                llama_batch_free(batch);
                llama_free(ctx_llama);
                llama_model_free(model_llama);
                whisper_free(ctx_wsp);
                llama_backend_free();
                return 1;
            }
            n_past = static_cast<int>(embd_inp.size());
        }
    }
    double llama_end_time = get_current_time_ms();
    double llama_time_total = llama_end_time - llama_start_time;
    if (llama_time_total > 0.001) {
        printf("\nLlama start prompt: %zu/%d tokens in %.3f s at %.0f t/s\n",
               embd_inp.size(), params.ctx_size,
               llama_time_total,
               static_cast<double>(embd_inp.size() / llama_time_total));
    } else {
        printf("\nLlama start prompt: %zu/%d tokens\n",
               embd_inp.size(), params.ctx_size);
    }
    if (params.verbose_prompt) {
        fprintf(stdout, "\n");
        fprintf(stdout, "%s\n", prompt_llama.c_str());
        fflush(stdout);
    }

    // --- 22.26. Сравнение сессии ---
    size_t n_matching_session_tokens = 0;
    if (session_tokens.size()) {
        for (llama_token id : session_tokens) {
            if (n_matching_session_tokens >= embd_inp.size() ||
                id != embd_inp[n_matching_session_tokens]) break;
            n_matching_session_tokens++;
        }
    }
    bool need_to_save_session = !path_session.empty() &&
        n_matching_session_tokens < (embd_inp.size() * 3 / 4);
    if (need_to_save_session && !path_session.empty()) {
        session_tokens = embd_inp;
    }

    // --- 22.27. Приветствие ---
    printf("%s : done! start speaking in the microphone\n", __func__);
    const std::string wake_cmd = params.wake_cmd;
    if (!wake_cmd.empty())
        printf("%s : the wake-up command is: '%s'\n", __func__, wake_cmd.c_str());
    printf("\n\033[90mVoice commands: Stop(Ctrl+Space), Regenerate(Ctrl+Right), "
           "Delete(Ctrl+Delete), Reset(Ctrl+R)\033[0m\n\n");
    if (params.push_to_talk)
        printf("\033[90mPush-to-talk: hold 'Alt' to speak\033[0m\n\n");
    fflush(stdout);

    // --- 22.28. Флаги состояния ---
    g_bot_state.store(BotState::IDLE);
    g_interrupt_reason.store(InterruptReason::NONE);
    g_interrupt_processed.store(false);
    g_shutting_down.store(false);
    g_reset_in_progress.store(false);
    g_cancel_tts_requests.store(false);
    g_tts_muted.store(false);
    g_tts_busy.store(false);

    // Инициализируем глобалы для sanitize_user_text: чтобы случайная
    // вставка "Адам: ..." / "Эмма: ..." в user turn не воспринималась
    // моделью как готовая история диалога.
    g_sanitize_person = params.person;
    g_sanitize_bot = current_bot_name;
    audio.clear();
    const int n_ctx = llama_n_ctx(ctx_llama);
    n_past = static_cast<int>(embd_inp.size());

    std::vector<int> past_prev_arr{};
    int n_past_prev = 0;
    int n_session_consumed = !path_session.empty() && session_tokens.size() > 0
        ? static_cast<int>(session_tokens.size()) : 0;
    std::vector<llama_token> embd;
    std::string text_heard_prev;
    std::string text_heard_trimmed;
    int new_command_allowed = 1;

    // --- 22.29. Локальные переменные для генерации ---
    std::chrono::steady_clock::time_point last_command_time =
        std::chrono::steady_clock::now();

    // --- 22.30. Антипромпты ---
    // stop_strings (из пресета) + хардкод-маркеры eot + (опционально '\n')
    // + "Адам: " + stop_words.
    std::vector<std::string> antiprompts = preset_d.antiprompts;

    // WHY: "</end_of_turn>" (с "</") — не Gemma-тег. Gemma использует
    // "<end_of_turn>" (без "</"). Убран лишний литерал.
    for (const char * ap : {"<|eot_id|>", "<|im_end|>", "<end_of_turn>",
                            "<|end|>", "<|endoftext|>"}) {
        if (std::find(antiprompts.begin(), antiprompts.end(), ap)
            == antiprompts.end()) {
            antiprompts.push_back(ap);
        }
    }

    if (!params.allow_newline) {
        antiprompts.push_back("\n");
        if (params.verbose) {
            fprintf(stderr, "[Antiprompts] Добавлен '\\n' (нет --allow-newline)\n");
        }
    }

    antiprompts.push_back(params.person + chat_symb);
    // WHY: имя бота тоже должно быть антипромптом. Без этого модель
    // генерирует "Эмма: " в начале ответа, и оно печатается поверх
    // уже выведенного цветного префикса (симптом "Эмма: Эмма: ...").
    antiprompts.push_back(current_bot_name + chat_symb);
    // WHY: «голые» имена с двоеточием БЕЗ пробела. Вариант "Имя: "
    // не ловил "Адам:\n(текст)" — при разрешённом --allow-newline
    // модель дописывала реплику ЗА пользователя (подмена ролей).
    // Голый вариант срабатывает на токен раньше и закрывает ветку
    // с переводом строки. Риск ложного срабатывания («Его звали
    // Адам:») сознательно принят: в голосовом диалоге имя пользователя
    // с двоеточием в ответе бота — почти всегда ролевой сбой, и
    // ранняя остановка дешевле, чем уехавшая роль.
    antiprompts.push_back(params.person + ":");
    antiprompts.push_back(current_bot_name + ":");
    // WHY: ChatML-заголовки как ЛИТЕРАЛЬНЫЙ текст. Если модель
    // воспроизводит разметку обучения байтами (не спецтокенами),
    // is_control (23.16.8.3) не срабатывает, а полный user_prefix
    // из пресета требует дословного "\n\n" в хвосте. Заголовок
    // "user"/"assistant"/"system" в середине ответа — это попытка
    // открыть чужой ход: останавливаем немедленно.
    for (const char * rp : {"<|start_header_id|>user",
                            "<|start_header_id|>assistant",
                            "<|start_header_id|>system"}) {
        if (std::find(antiprompts.begin(), antiprompts.end(), rp)
            == antiprompts.end()) {
            antiprompts.push_back(rp);
        }
    }
    if (!params.stop_words.empty()) {
        size_t start = 0, end = params.stop_words.find(';');
        auto add_word = [&](std::string w) {
            if (w.length() >= 2) {
                w = string_replace_all(w, "\\r", "\r");
                w = string_replace_all(w, "\\n", "\n");
                if (std::find(antiprompts.begin(), antiprompts.end(), w)
                    == antiprompts.end()) {
                    antiprompts.push_back(w);
                }
            }
        };
        if (end == std::string::npos) {
            add_word(params.stop_words);
        }
        else {
            while (start < params.stop_words.size()) {
                std::string word = params.stop_words.substr(start, end - start);
                add_word(word);
                start = end + 1;
                end = params.stop_words.find(';', start);
                if (end == std::string::npos) end = params.stop_words.size();
            }
        }
    }

    {
        std::sort(antiprompts.begin(), antiprompts.end());
        antiprompts.erase(std::unique(antiprompts.begin(), antiprompts.end()),
                          antiprompts.end());
    }

    // --- 22.31. Мягкий лимит токенов ---
    // WHY: ctx_size/3 при 8096 даёт ~2698 токенов. В символах (×3) это
    // ~8094 знака — пользователь должен говорить >2 минут непрерывно,
    // прежде чем накопленный текст отправится в основной цикл и появится
    // в консоли. Ограничиваем 256 токенами (~768 символов, ~30–40 сек
    // речи). Это обеспечивает своевременную отправку без чрезмерного
    // дробления: 768 символов — примерно 2–3 законченных предложения.
    g_soft_limit_tokens.store(std::min(256, params.ctx_size / 3));
    if (params.verbose) {
        fprintf(stderr, "[Limits] soft_limit_tokens=%d (capped from ctx_size/3=%d)\n",
                g_soft_limit_tokens.load(), params.ctx_size / 3);
    }

    // --- 22.32. Запуск фоновых потоков ---
    std::thread input_thread(input_thread_func);
    std::thread shortcut_thread([&]() { keyboard_shortcut_func(params); });
    std::thread audio_thread([&]() {
        audio_input_thread_func(ctx_wsp, params, audio);
    });
    std::thread tts_worker(tts_worker_func);

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    {
        std::lock_guard<std::mutex> lock(g_display_mutex);
        g_display_text.clear();
    }

    llama_start_time = 0.0;
    double llama_start_generation_time = 0.0;
    llama_end_time = 0.0;
    llama_time_total = 0.0;
    std::string user_typed = "";
    bool user_typed_this = false;

    // --- 22.33. Заголовок окна ---
    update_console_title(current_bot_name, "Listening");

    // --- 22.34.1. Кэш последнего ответа «погугли» ---
    // Регенерация «погугли»-хода должна видеть ТЕ ЖЕ данные, что и
    // оригинальный ход: regen не опрашивает сервер повторно, а без инъекции
    // модель отвечает на голую команду «погугли …» и выдумывает цифры.
    // Обновляется в 23.13, читается в regen (23.13).
    std::string last_search_query = "";
    std::string last_search_data = "";

    // --- 22.34. Стартовое приглашение ---
    print_user_prompt(params.person);

    // ========================================================================
    // 22.35. ХЕЛПЕРЫ ДЛЯ ОСНОВНОГО ЦИКЛА
    // ========================================================================
    // Назначение: make_tts_req, wait_for_tts_idle, rebuild_kv_from_current_prompt,
    //   close_assistant_turn, clear_snapshot_only, clear_pending_and_snapshot.
    //
    // Инварианты:
    //   • make_tts_req заполняет все поля TtsRequest из текущих значений.
    //   • wait_for_tts_idle ждёт не дольше sleep_before_xtts и прерывается
    //     при g_interrupt_reason != NONE.
    //   • rebuild_kv_from_current_prompt берёт unique_lock, чистит KV,
    //     пересобирает embd_inp из current_prompt.
    //   • close_assistant_turn НЕ берёт g_llama_rw_mutex — вызывающий
    //     держит shared_lock или unique_lock. Декодирует bot_suffix
    //     (<|eot_id|>) в KV и добавляет в embd_inp. Идемпотентна.
    //   • clear_snapshot_only — сброс эпохи БЕЗ стирания речи и VAD (И4).
    //   • clear_pending_and_snapshot = clear_snapshot_only + очистка
    //     g_accumulated_text/g_display_text + g_force_vad_reset (И4).
    //   • clear_pending_and_snapshot вызывается при любом изменении
    //     состояния хода (stop, reset, call, delete, regen) — чтобы
    //     auto-continue не восстановил устаревший snapshot и не подхватил
    //     pending-реплику из другой «эпохи».
    //   • google — только clear_snapshot_only (D1): он не меняет контекст,
    //     только отвечает; речь пользователя, накопленная во время HTTP,
    //     не должна теряться. repeat — не сбрасывает ничего (D2).

    auto make_tts_req = [&](const std::string& text) {
        TtsRequest req;
        req.text = text;
        req.voice = current_voice;
        // "auto" относится к распознаванию Whisper, а не к языку XTTS.
        // До полноценной передачи определённого языка в TTS используем русский
        // как язык приложения по умолчанию.
        req.language = (params.language == "auto")
            ? "ru"
            : params.language;
        req.url = params.xtts_url;
        req.stop_seq = preset_d.stop_sequence;
        req.bot_sfx = preset_d.bot_suffix;
        req.user_sfx = preset_d.user_suffix;
        req.chat_symb = chat_symb;
        req.person = params.person;
        req.bot = current_bot_name;
        return req;
    };

    auto wait_for_tts_idle = [&]() {
        if (params.sleep_before_xtts <= 0) return;
        if (!g_tts_busy.load()) return;

        int remaining = params.sleep_before_xtts;
        while (g_tts_busy.load() && remaining > 0 &&
               g_interrupt_reason.load() == InterruptReason::NONE) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            remaining -= 20;
        }
    };

    auto rebuild_kv_from_current_prompt = [&]() -> bool {
        std::unique_lock<std::shared_mutex> wlock(g_llama_rw_mutex);
        llama_context* active = g_ctx_llama_atomic.load();
        if (!active) {
            fprintf(stderr, "[rebuild_kv] ERROR: ctx_llama is null\n");
            return false;
        }

        llama_memory_seq_rm(llama_get_memory(active), 0, -1, -1);

        embd_inp.clear();
        auto append_part = [&](const std::string& part, bool parse_special) {
            if (part.empty()) return;
            std::vector<llama_token> toks =
                llama_tokenize_ex(active, part, /*add_special=*/false, parse_special);
            embd_inp.insert(embd_inp.end(), toks.begin(), toks.end());
        };
        append_part(preset_d.sys_prefix, true);
        append_part(current_prompt, false);
        append_part(preset_d.sys_suffix, true);
        ensure_bos_in_prompt(embd_inp, active, vocab_llama, add_bos_token, preset_d);

        if (embd_inp.empty()) {
            fprintf(stderr, "[rebuild_kv] ERROR: empty embd_inp\n");
            return false;
        }

        size_t total = embd_inp.size();
        size_t offset = 0;
        while (offset < total) {
            size_t chunk = std::min(static_cast<size_t>(params.batch_size),
                                    total - offset);
            batch.n_tokens = static_cast<int>(chunk);
            for (size_t i = 0; i < chunk; ++i) {
                batch.token[i] = embd_inp[offset + i];
                batch.pos[i] = static_cast<int>(offset + i);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = ((offset + i) == total - 1) ? 1 : 0;
            }
         if (llama_decode(active, batch)) {
             fprintf(stderr, "[rebuild_kv] decode failed at offset %zu\n", offset);
             // WHY: в KV легли только чанки [0, offset), а embd_inp уже
             // содержит ВЕСЬ новый промпт; n_past при этом остался от
             // прошлого диалога. Без выравнивания И1 нарушен, и следующий
             // ход декодирует по позициям, которых в KV нет.
             llama_memory_seq_rm(llama_get_memory(active), 0,
                                 static_cast<int>(offset), -1);
             embd_inp.resize(offset);
             n_past = static_cast<int>(embd_inp.size());
             n_session_consumed = n_past;
             session_tokens = embd_inp;
             fprintf(stderr, "[rebuild_kv] KV выровнен по декодированному "
                     "префиксу: n_past=%d\n", n_past);
             return false;
         }
            offset += chunk;
        }
        n_past = static_cast<int>(embd_inp.size());
        n_session_consumed = n_past;
        session_tokens = embd_inp;

        recalc_n_keep(static_cast<int>(embd_inp.size()));

        past_prev_arr.clear();
        text_heard_prev.clear();

        return true;
    };

    // close_assistant_turn — декодирует bot_suffix (<|eot_id|>) в KV и
    // добавляет его в embd_inp, чтобы следующий ход видел закрытый
    // assistant turn (И2). Вызывается при нормальном завершении (23.17),
    // при barge-in без auto-continue (23.14), после iSWA-truncate (23.16.5),
    // после delete-отката (23.13).
    //
    // НЕ берёт g_llama_rw_mutex — вызывающий держит shared_lock или
    // unique_lock. Это позволяет вызывать из 23.17 (shared_lock),
    // 23.14 (shared_lock), 23.16.5 (unique_lock уже взят), 23.13 (shared_lock).
    //
    // Идемпотентна: если embd_inp уже оканчивается на bot_suffix — no-op.
    // При decode fail: embd_inp/n_past не трогаются, need_to_save_session
    // ставится в true (сессия пересохранится без <|eot_id|>).
    auto close_assistant_turn = [&](llama_context* active_ctx) -> bool {
        if (!active_ctx) return false;
        if (preset_d.bot_suffix.empty()) return true;

        std::vector<llama_token> eot_tokens = llama_tokenize_ex(
            active_ctx, preset_d.bot_suffix, /*add_bos=*/false, /*parse_special=*/true);
        if (eot_tokens.empty()) return true;

        // Уже закрыт? (модель могла сама сгенерировать <|eot_id|>,
        // и он не был съеден как stop — маловероятно, но проверяем).
        if (embd_inp.size() >= eot_tokens.size()) {
            size_t off = embd_inp.size() - eot_tokens.size();
            if (std::equal(eot_tokens.begin(), eot_tokens.end(),
                           embd_inp.begin() + off)) {
                return true;
            }
        }

        // И1: n_past == embd_inp.size() до вызова.
        if (n_past != static_cast<int>(embd_inp.size())) {
            if (params.verbose) {
                fprintf(stderr, "[close_turn] n_past (%d) != embd_inp (%zu), пропуск\n",
                        n_past, embd_inp.size());
            }
            return false;
        }

        batch.n_tokens = static_cast<int>(eot_tokens.size());
        for (size_t i = 0; i < eot_tokens.size(); ++i) {
            batch.token[i]    = eot_tokens[i];
            batch.pos[i]      = n_past + static_cast<int>(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]   = 0;
        }
        if (llama_decode(active_ctx, batch) != 0) {
            if (params.verbose) {
                fprintf(stderr, "[close_turn] decode <|eot_id|> failed\n");
            }
            need_to_save_session = true;
            return false;
        }

        embd_inp.insert(embd_inp.end(), eot_tokens.begin(), eot_tokens.end());
        n_past = static_cast<int>(embd_inp.size());
        n_session_consumed = n_past;
        session_tokens = embd_inp;
        need_to_save_session = true;

        if (params.verbose) {
            fprintf(stderr, "[close_turn] <|eot_id|> decoded, n_past=%d\n", n_past);
        }
        return true;
    };

    // clear_snapshot_only — сбрасывает только snapshot эпохи хода,
    // не трогая накопленную речь и VAD (И4). Для google/repeat.
    //
    // D4: если стирается ЖИВОЙ snapshot прерванного barge-in'ом хода,
    // продолжение этого хода становится невозможно ни через auto-continue
    // (23.1), ни через E3 (23.14) — оба опираются на
    // g_saved_was_interrupted, который мы здесь обнуляем. Единственный
    // способ соблюсти И2 («<|eot_id|> в KV ⇔ следующий ход — новый user
    // turn») — закрыть turn ЗДЕСЬ, до стирания маркера: декодируем
    // bot_suffix в KV на позиции n_past. close_assistant_turn
    // идемпотентен: если контекст уже закрыт (нормальное завершение
    // прошлого хода) — это no-op, лишнего decode не будет.
    //
    // ВАЖНО: накопленную речь (g_accumulated_text) и VAD-состояние НЕ
    // трогаем — реплика, сказанная пользователем поверх прерванного
    // ответа (в т.ч. во время google-HTTP), не теряется. Семантика D1
    // сохраняется: «не менять диалог» относится к речи, а закрытие
    // оборванного turn — это починка структуры, а не потеря данных.
    auto clear_snapshot_only = [&]() {
        bool need_close_turn = false;
        {
            std::lock_guard<std::mutex> lock(g_saved_generation_mutex);
            need_close_turn = g_saved_was_interrupted;
            g_saved_was_interrupted = false;
            g_saved_embd_inp.clear();
            g_saved_n_past = 0;
            g_saved_timestamp = 0.0;
        }
        if (need_close_turn) {
            // Прерванный turn остаётся в KV незакрытым. Закрываем его
            // <|eot_id|>, иначе следующий user turn ляжет в KV сразу
            // после обрывка assistant-ответа без разделителя, и модель
            // будет достраивать чужую мысль (И2 нарушена до конца
            // диалога). Блокировку берём здесь: вызывающие (23.9, 23.13)
            // держат только свои мьютексы, g_llama_rw_mutex свободен.
            std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
            llama_context* active = g_ctx_llama_atomic.load();
            if (active) close_assistant_turn(active);
        }
        g_pending_continue_request.store(false);
        // WHY: g_pending_llm_request/g_pending_llm_text здесь БОЛЬШЕ
        // не стираются. Единственный прямой вызов clear_snapshot_only —
        // google (D1: «не менять диалог» относится и к речи). Речь,
        // успевшая уйти в pending по soft-limit (20.13) во время
        // google-HTTP, теперь доедет до 23.2 следующей итерации и будет
        // обработана как обычная реплика. Полная очистка pending живёт
        // в clear_pending_and_snapshot — там, где реально меняется эпоха.
    };

    // clear_pending_and_snapshot — единая точка сброса «эпохи хода» (И4).
    // Вызывается при stop / reset / call / delete / regen. Гарантирует,
    // что auto-continue не восстановит снапшот от старой персоны или
    // старого контекста, и что pending-реплика не «перетечёт» в новый ход.
    auto clear_pending_and_snapshot = [&]() {
        clear_snapshot_only();
        {
            std::lock_guard<std::mutex> lock(g_text_accumulator_mutex);
            g_accumulated_text.clear();
        }
        {
            std::lock_guard<std::mutex> lock(g_display_mutex);
            g_display_text.clear();
        }
        {
            // Перенесено из clear_snapshot_only: полная очистка pending
            // нужна только при смене эпохи хода (stop/reset/call/delete).
            std::lock_guard<std::mutex> lock(g_pending_llm_mutex);
            g_pending_llm_request.store(false);
            g_pending_llm_text.clear();
        }
        // WHY: regen-флаг сбрасывается вместе с эпохой. Если regen-ход
        // был прерван «стопом» ДО первого токена, флаг оставался true,
        // и ПЕРВЫЙ токен следующего, постороннего вопроса
        // сэмплировался из smpl_regen (temp+0.5) — случайная
        // «странность» первого слова без видимой причины.
        // Для самого regen это безопасно: он ставит флаг ПОСЛЕ вызова
        // clear_pending_and_snapshot (23.13), перед провалом в 23.14.
        g_regen_pending.store(false);
        g_force_vad_reset.store(true);
    };

    // --- 22.35.1. Закрытие «висящего» assistant turn после загрузки сессии ---
    // WHY: need_to_save_session встаёт в true посреди хода (K-shift/iSWA,
    //   23.16.5), и 23.16.8.1 сохраняет файл сессии с ОТКРЫТЫМ assistant turn
    //   (без <|eot_id|>). Если приложение завершится до конца хода (23.18 при
    //   was_interrupted_final не сохраняет), следующий старт восстановит KV
    //   с незакрытым ходом: первая реплика пользователя ляжет сразу после
    //   обрывка ответа — И2 нарушена, модель достроит чужую мысль.
    // Физический смысл: сессия валидна, только когда KV заканчивается
    //   закрытым turn'ом. Реальные точки сохранения дают ровно два вида
    //   хвоста: закрытый system block (стартовое сохранение) и закрытый ход
    //   (23.18) — close_assistant_turn на них no-op (идемпотентность по
    //   хвосту, decode не вызывается); и открытый ход (сохранение после
    //   K-shift) — bot_suffix декодируется на n_past, И1/И2 восстанавливаются
    //   ДО первого user turn. Потоки llama не трогают, shared_lock достаточен.
    // WHY: сессия, совпадающая по длине со свежим системным промптом,
    // НЕ содержит открытого assistant turn — декод <|eot_id|> после
    // system block создавал «фантомное» закрытие при каждом рестарте.
    // Для сессий длиннее промпта close_assistant_turn сам no-op, если
    // хвост уже закрыт (идемпотентность по eot-хвосту).
    if (session_loaded_ok &&
        embd_inp.size() > fresh_sys_prompt_tokens) {
        std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
        llama_context* active = g_ctx_llama_atomic.load();
        if (active) close_assistant_turn(active);
    }

     // ========================================================================
    // 23. ОСНОВНОЙ ЦИКЛ ОБРАБОТКИ ВВОДА И КОМАНД
    // ========================================================================
    // Назначение: каждая итерация —
    //   1) проверяет auto-continue после barge-in;
    //   2) забирает текст из audio-потока (g_pending_llm_request);
    //   3) забирает текст с клавиатуры (input_queue);
    //   4) обрабатывает горячие клавиши (g_hotkey_pressed);
    //   5) разбирает команды;
    //   6) формирует промпт user turn + bot prefix;
    //   7) генерирует ответ;
    //   8) отправляет видимый текст в TTS-буфер;
    //   9) печатает новое приглашение пользователя.
    //
    // Инварианты:
    //   • g_pending_continue_request обрабатывается ДО ввода с клавиатуры.
    //   • «Стоп» — отдельный случай (23.9), до очистки текста.
    //   • Команды (google/call/regen/repeat/delete/reset)
    //     обрабатываются в 23.13, до генерации.
    //   • Любая команда, меняющая состояние хода (stop/reset/call/delete/regen),
    //     вызывает clear_pending_and_snapshot() — единая точка (И4).
    //     google/repeat вызывают только clear_snapshot_only() (D1, D2).
    //   • show_user_replica — единственная точка печати реплики Адама.
    //   • close_assistant_turn вызывается при нормальном завершении (E2),
    //     при barge-in без auto-continue (E3), после iSWA-truncate (E4),
    //     после delete-отката (D3). Инвариант И2.

    while (is_running) {

        // --- 23.0. SDL-события и проверка shutdown ---
        is_running = sdl_poll_events();
        if (!is_running) {
            printf("\n[Shutdown requested, cleaning up...]\n");
            break;
        }
        if (g_shutting_down.load()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::string text_heard = "";
        user_typed_this = false;
        // Данные «погугли» для ТЕКУЩЕГО хода: заполняются в 23.13,
        // используются и очищаются в 23.15. Живут одну итерацию цикла.
        std::string turn_search_query;
        std::string turn_search_data;
        bool turn_has_search = false;
        bool turn_search_is_news = false; // дайджест = новости (11.4.1)
        bool turn_replica_printed = false;

        // --- 23.1. Автопродолжение после barge-in ---
        // g_pending_continue_request ставится audio-потоком (20.12) при
        // тишине после barge-in. Восстанавливаем сохранённый снимок
        // embd_inp/n_past — но ТОЛЬКО если он синхронизирован (см. 23.16.1).
        if (g_pending_continue_request.load()) {
            // WHY: если реплика пользователя уже ждёт в pending_llm,
            // продолжение отменяем в пользу новой речи. E3 в 23.14
            // закроет прерванный turn, реплика пойдёт обычным ходом.
            if (g_pending_llm_request.load()) {
                g_pending_continue_request.store(false);
                continue;
            }
            bool can_continue = false;
            {
                std::lock_guard<std::mutex> lock(g_saved_generation_mutex);
                can_continue = g_saved_was_interrupted && !g_saved_embd_inp.empty();
                if (can_continue) {
                    embd_inp = g_saved_embd_inp;
                    n_past = g_saved_n_past;
                    g_saved_was_interrupted = false;
                }
            }
            g_pending_continue_request.store(false);
            if (!can_continue) {
                // Рассинхронизация или пустой снимок — auto-continue
                // невозможен. Пропускаем ход, ждём новой реплики.
                // n_past и embd_inp остаются согласованными.
                continue;
            }
            text_heard = "";
            user_typed = "";
            force_speak = true;
            // Пользователь не говорил — реплики Адама нет. Сбрасываем
            // флаг "приглашение уже напечатано", чтобы print_bot_prefix
            // не приклеился к пустому "Адам: ". g_need_blank_before_next
            // уже true (после [int]) — пустая строка между парами сохранится.
            g_initial_prompt_printed = false;
        }

        // --- 23.2. Запрос из audio-потока ---
        {
            std::lock_guard<std::mutex> lock(g_pending_llm_mutex);
            if (g_pending_llm_request.load() && !g_pending_llm_text.empty()) {
                user_typed = g_pending_llm_text;
                user_typed_this = true;
                g_pending_llm_text.clear();
                g_pending_llm_request.store(false);
            }
        }

        // --- 23.3. Клавиатурный ввод ---
        // Если пользователь ввёл с клавиатуры — отменяем pending_llm_request,
        // чтобы не смешивать голос и текст.
        bool user_input_from_keyboard = false;
        // WHY: guard !force_speak. При auto-continue (23.1 восстановил
        // снимок прерванного хода) новой реплики от пользователя НЕТ.
        // Без guard'а input_queue потреблялся бы в user_typed (23.5
        // переливает его в text_heard и обнуляет), а 23.14 при
        // force_speak == true реплику не добавляет — строка ТИХО
        // ТЕРЯЛАСЬ. Оставляем ввод в очереди: он будет обработан
        // следующей итерацией, после завершения продолженного хода.
        if (!force_speak) {
            std::lock_guard<std::mutex> lock(input_mutex);
            if (!input_queue.empty()) {
                std::string buffer;
                while (!input_queue.empty()) {
                    buffer += input_queue.front() + " ";
                    input_queue.pop();
                }
                trim(buffer);
                if (!buffer.empty()) {
                    // Голосовая реплика, ожидающая отправки, не теряется:
                    // возвращаем её в аккумулятор — аудио-поток отправит её
                    // следующим ходом (после клавиатурной).
                    std::string pending_voice;
                    {
                        std::lock_guard<std::mutex> pl(g_pending_llm_mutex);
                        if (g_pending_llm_request.load() &&
                            !g_pending_llm_text.empty()) {
                            pending_voice = g_pending_llm_text;
                            g_pending_llm_request.store(false);
                            g_pending_llm_text.clear();
                        }
                    }
                    // WHY: 23.2 выше мог уже забрать pending в user_typed —
                    // тогда проверка pending_voice выше всегда пуста, а
                    // user_typed = buffer ЗАТИРАЛ голосовую реплику. Переносим
                    // её в pending_voice и возвращаем в аккумулятор.
                    if (pending_voice.empty() && user_typed_this &&
                        !user_typed.empty()) {
                        pending_voice = user_typed;
                        user_typed.clear();
                    }
                    if (!pending_voice.empty()) {
                        std::lock_guard<std::mutex> ta(g_text_accumulator_mutex);
                        if (!g_accumulated_text.empty()) g_accumulated_text += " ";
                        g_accumulated_text += pending_voice;
                    }
                    user_typed = buffer;
                    user_typed_this = true;
                    user_input_from_keyboard = true;
                }
            }
        }

        // --- 23.4. Горячие клавиши ---
        std::string hk_copy;
        {
            std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
            hk_copy = g_hotkey_pressed;
            if (!(params.push_to_talk && hk_copy == "Alt")) {
                g_hotkey_pressed = "";
            }
        }
        if (!hk_copy.empty()) {
            if (hk_copy == "Ctrl+Space") { user_typed = "Stop"; user_typed_this = true; }
            else if (hk_copy == "Ctrl+Right") { user_typed = "Regenerate"; user_typed_this = true; }
            else if (hk_copy == "Ctrl+Delete") { user_typed = "Delete"; user_typed_this = true; }
            else if (hk_copy == "Ctrl+R") { user_typed = "Reset"; user_typed_this = true; }
        }

        // --- 23.5. Проверка наличия текста ---
        if (user_typed.empty() && !force_speak) continue;
        std::string display_text_for_ui = user_typed;
        trim(display_text_for_ui);
        text_heard = user_typed;
        user_typed = "";
        trim(text_heard);
        if (text_heard.empty() && !force_speak) continue;

        // Защита от случайной вставки огромного текста (например,
        // всего предыдущего диалога) в user turn. Обрезаем до
        // MAX_USER_INPUT_CHARS с сохранением UTF-8 границ.
        // Лимит применяется ТОЛЬКО к клавиатурному вводу: голос уже
        // ограничен g_soft_limit_tokens в 20.13.
        if (!force_speak && user_input_from_keyboard &&
            utf8_length(text_heard) > static_cast<int>(MAX_USER_INPUT_CHARS)) {
            int orig_len = utf8_length(text_heard);
            text_heard = utf8_substr(text_heard, 0,
                static_cast<unsigned int>(MAX_USER_INPUT_CHARS));
            if (params.verbose) {
                fprintf(stderr,
                    "[Input] Обрезано: %d -> %zu символов (MAX_USER_INPUT_CHARS)\n",
                    orig_len, MAX_USER_INPUT_CHARS);
            }
        }

        // --- 23.6. Wake command (если задан) ---
        // WHY: сравнение в нижнем регистре. Whisper капитайзит первое слово
        // («Эмма включись»), регистрозависимое find != 0 отбрасывало реплику.
        // LowerCase сохраняет байтовую длину, substr по длине wake_lower
        // корректен.
        if (!params.wake_cmd.empty() && !force_speak) {
            std::string heard_lower = LowerCase(text_heard);
            std::string wake_lower = LowerCase(params.wake_cmd);
            if (heard_lower.find(wake_lower) != 0) continue;
            text_heard = text_heard.substr(wake_lower.length());
            trim(text_heard);
        }

        // --- 23.7. Удаление префикса имени пользователя ---
        if (!text_heard.empty()) {
            std::string heard_lower = LowerCase(text_heard);
            std::string person_lower = LowerCase(params.person);
            bool removed = false;
            if (heard_lower.find(person_lower + ":") == 0) {
                text_heard = text_heard.substr(person_lower.length() + 1);
                removed = true;
            }
            else if (heard_lower.find(person_lower + " :") == 0) {
                text_heard = text_heard.substr(person_lower.length() + 2);
                removed = true;
            }
            if (removed) trim(text_heard);
        }

        // --- 23.8. Хелпер печати реплики пользователя ---
        // Если префикс "Адам: " уже напечатан — дописываем текст в ту же
        // строку (даже при typed), иначе строка останется пустой и
        // следующий print_bot_prefix приклеится ("Адам:Эмма:").
        // Если префикса нет — begin_new_pair + print_replica.
        auto show_user_replica = [&](const std::string& text,
                                      const std::string& status,
                                      bool typed) {
            if (g_initial_prompt_printed) {
                std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
                // WHY: readline при вводе с клавиатуры обычно сам печатает
                // '\n' после введённой строки. Но при вставке из буфера
                // обмена или при пустом status перевод строки может не
                // напечататься. Гарантируем '\n' в обеих ветках, чтобы
                // следующая реплика не склеилась с текущей.
                if (!typed) {
                    if (!text.empty()) {
                        printf("%s", text.c_str());
                    }
                    if (!status.empty()) {
                        printf(" %s[%s]%s", C_CMD, status.c_str(), C_RESET);
                    }
                    printf("\n");
                } else {
                    // WHY: статус команды при клавиатурном вводе встаёт В
                    // КОНЕЦ строки реплики — «Друг: погугли новости
                    // [google]», как при голосовом вводе. На новую строку
                    // статус не печатается никогда, к «Эмма:» не приклеивается:
                    // строка реплики закрывается '\n' только ПОСЛЕ статуса.
                    // readline после Enter может оставить курсор как на
                    // следующей строке (эхо Enter), так и в конце строки
                    // реплики — оба случая разбираются ниже через ряд,
                    // сохранённый в 3.22.1. Windows — SetConsoleCursorPosition
                    // (работает даже без VT-режима), POSIX —
                    // ANSI-последовательность.
                    if (!status.empty()) {
                        // Видимая ширина строки «Имя: текст»: имя (4), «: »
                        // и текст. ANSI-коды цвета ширины не имеют.
                        const int cols = static_cast<int>(
                            utf8_length(make_padded_name(params.person)) +
                            2 + utf8_length(text));
                        bool cursor_moved = false;
#ifdef _WIN32
                        {
                            HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
                            CONSOLE_SCREEN_BUFFER_INFO csbi;
                            if (GetConsoleScreenBufferInfo(hOut, &csbi) &&
                                cols < csbi.dwSize.X) {
                                // Целевая строка — строка реплики пользователя:
                                // статус дописывается В КОНЕЦ реплики, как
                                // [tts] в конце строки Эммы. На новую строку
                                // статус не печатается никогда. readline после
                                // Enter либо перевёл курсор на строку ниже
                                // (обычное эхо, реплика на строку выше), либо
                                // оставил курсор в конце строки реплики —
                                // сохранённый ряд 3.22.1 различает оба случая.
                                int target_row = -1;
                                if (g_user_prompt_row >= 0 &&
                                    g_user_prompt_row <
                                        csbi.dwCursorPosition.Y) {
                                    // Эхо '\n' было: реплика на строку выше.
                                    target_row = csbi.dwCursorPosition.Y - 1;
                                } else if (g_user_prompt_row >= 0) {
                                    // Эха не было: курсор в конце реплики.
                                    target_row = csbi.dwCursorPosition.Y;
                                } else if (csbi.dwCursorPosition.Y > 0) {
                                    // Ряд приглашения неизвестен — запасной
                                    // путь, как раньше: строка выше.
                                    target_row = csbi.dwCursorPosition.Y - 1;
                                }
                                if (target_row >= 0) {
                                    COORD pos;
                                    pos.X = static_cast<SHORT>(cols);
                                    pos.Y = static_cast<SHORT>(target_row);
                                    cursor_moved =
                                        (SetConsoleCursorPosition(hOut, pos) != 0);
                                }
                            }
                        }
#else
                        printf("\033[1A\033[%dC", cols);
                        fflush(stdout);
                        cursor_moved = true;
#endif
                        if (!cursor_moved) {
                            // Редкий сбой (перенаправленный вывод): статус на
                            // своей строке, но с '\n' — слипания не будет.
                            printf("\n");
                        }
                        printf(" %s[%s]%s\n", C_CMD, status.c_str(), C_RESET);
                        fflush(stdout);
                    }
                }
                fflush(stdout);
                g_initial_prompt_printed = false;
                // WHY: реплика напечатана и завершена '\n'. Следующая пара
                // должна начинаться с пустой строки, если между ними была
                // status-строка ([tts], [int], [stop]). Ставим флаг, чтобы
                // print_user_prompt поставил пустую строку перед следующим
                // "Адам: ".
                g_need_blank_before_next = true;
            } else {
                begin_new_pair();
                print_replica(C_USER, params.person, text, status);
            }
        };

        // ====================================================================
        // 23.9. КОМАНДА «СТОП»
        // ====================================================================
        // Отдельный случай: g_tts_muted + ожидание g_tts_busy.
        // clear_pending_and_snapshot() — сбрасывает auto-continue и pending.
        // g_force_vad_reset = true — audio-поток сбросит VAD.
        // Если идёт генерация — MANUAL_STOP, иначе NONE + IDLE.
        // <|eot_id|> для MANUAL_STOP добавляется в 23.17 (E2).
        {
            std::string lower_text = LowerCase(text_heard);
            if (!force_speak && is_stop_command(lower_text)) {
                g_command_in_progress.store(true);

                clear_pending_and_snapshot();

                g_tts_muted.store(true);
                g_cancel_tts_requests.store(true);
                clear_tts_queue();

                {
                    std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
                    if (g_initial_prompt_printed) {
                        printf("%s %s[stop]%s\n",
                               display_text_for_ui.c_str(),
                               C_STOP, C_RESET);
                        g_initial_prompt_printed = false;
                    } else {
                        printf("\n");
                        std::string padded = make_padded_name(params.person);
                        printf("%s%s%s: %s %s[stop]%s\n",
                               C_USER, padded.c_str(), C_RESET,
                               display_text_for_ui.c_str(),
                               C_STOP, C_RESET);
                    }
                    fflush(stdout);
                    g_need_blank_before_next = true;
                }

                audio.clear();

                if (g_bot_state.load() == BotState::GENERATING) {
                    g_interrupt_reason.store(InterruptReason::MANUAL_STOP);
                    g_interrupt_processed.store(true);
                }
                else {
                    g_interrupt_reason.store(InterruptReason::NONE);
                    g_interrupt_processed.store(false);
                    g_bot_state.store(BotState::IDLE);
                }

                std::string dummy;
                allow_xtts_file(dummy, 0);

                for (int i = 0; i < 60 && g_tts_busy.load(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }

                update_console_title(current_bot_name, "Listening");
                g_command_in_progress.store(false);
                print_user_prompt(params.person);
                continue;
            }
        }

        // --- 23.10. Очистка распознанного текста ---
        try {
            static const std::regex re_brackets(R"(\[[^\[\]]*\])");
            text_heard = std::regex_replace(text_heard, re_brackets, "");
        } catch (const std::regex_error&) {}
        if (params.language == "en" && !user_typed_this) {
            static const std::regex re_eng_only("[^a-zA-Z0-9\\.,\\?!\\s\\:\\'\\-]");
            text_heard = std::regex_replace(text_heard, re_eng_only, "");
        }
        {
            size_t nl = text_heard.find('\n');
            if (nl != std::string::npos) text_heard.resize(nl);
        }
        // WHY: trim() эквивалентен regex "^\\s+" / "\\s+$", но не
        // компилирует паттерн на каждый вызов. В цикле 20 мс это
        // экономит ~20–100 мкс на итерацию.
        trim(text_heard);
        text_heard = RemoveTrailingCharactersUtf8(text_heard, ",");
        text_heard = RemoveTrailingCharactersUtf8(text_heard, ".");
        text_heard = RemoveTrailingCharactersUtf8(text_heard, "\xC2\xBB");
        text_heard = RemoveTrailingCharactersUtf8(text_heard, "[");
        text_heard = RemoveTrailingCharactersUtf8(text_heard, "]");
        text_heard = RemoveTrailingCharactersUtf8(text_heard, "\"");
        if (!text_heard.empty() && text_heard[0] == '.') text_heard.erase(0, 1);
        if (!text_heard.empty() && text_heard[0] == '[') text_heard.erase(0, 1);
        trim(text_heard);

        // --- 23.11. Детектор мусора ---
        bool is_garbage = false;
        if (!force_speak) {
            if (text_heard.empty() || text_heard == "!" || text_heard == "." ||
                text_heard == "?" || text_heard == "..." || text_heard == "!!" ||
                text_heard == "??") {
                is_garbage = true;
            }
            if (!is_garbage && is_hallucination(text_heard)) is_garbage = true;
            if (!is_garbage && text_heard == params.bot_name) is_garbage = true;
        }
        if (is_garbage) {
            text_heard = "";
            if (!force_speak) continue;
        }
        // WHY: regex "\s+$" компилировался на КАЖДУЮ итерацию цикла
        // (20 мс), а работа над text_heard_trimmed была мёртвой — ниже
        // text_heard_trimmed заново присваивается из text_heard (23.11).
        // trim() эквивалентен и дешевле (см. WHY выше по секции).
        trim(text_heard);
        if (!text_heard.empty()) {
            if (text_heard[0] == '.' || text_heard[0] == '!') {
                text_heard.erase(0, 1);
                trim(text_heard);
            }
            if (!text_heard.empty()) {
                size_t last_pos = text_heard.length() - 1;
                if (text_heard[last_pos] == '.' || text_heard[last_pos] == '!') {
                    text_heard.erase(last_pos, 1);
                    trim(text_heard);
                }
            }
        }
        text_heard_trimmed = LowerCase(text_heard);
        trim(text_heard_trimmed);
        fflush(stdout);

        // --- 23.12. Определение команд ---
        std::string user_command;
        bool is_google = false;

        auto contains_word = [](const std::string& haystack,
                                const std::string& needle) -> bool {
            if (needle.empty()) return false;
            size_t pos = 0;
            while ((pos = haystack.find(needle, pos)) != std::string::npos) {
                bool left_ok = is_utf8_word_boundary(haystack, pos);
                size_t end_pos = pos + needle.size();
                bool right_ok = true;
                if (end_pos < haystack.size()) {
                    std::string right_char = utf8_first_char(haystack.substr(end_pos));
                    right_ok = !utf8_is_word_char(right_char);
                }
                if (left_ok && right_ok) return true;
                pos = end_pos;
            }
            return false;
        };

        auto starts_with_prefix = [](const std::string& haystack,
                                     const std::string& prefix) -> bool {
            if (prefix.empty() || haystack.size() < prefix.size()) return false;
            return haystack.compare(0, prefix.size(), prefix) == 0;
        };

        // ---- google ----
        static const std::vector<std::string> google_prefixes = {
            "погугли", "гугл", "гугли", "поищи", "найди", "поиск",
            "загугли", "угли",
            "google", "search", "find"
        };
        // Триггеры поиска в ЛЮБОМ месте фразы («Эмма, поищи курс евро»,
        // «ну найди мне новости»). Раньше здесь были только «погугли»-
        // слова, а «поищи/найди/поиск» срабатывали лишь В НАЧАЛЕ фразы.
        static const std::vector<std::string> google_word_only = {
            "погугли", "загугли", "нагугли", "гугли",
            "поищи", "найди", "поиск",
            "google", "search"
        };
        // Вопросы-знания («что такое Байкал», «кто такой Пушкин») — тоже
        // ход в поисковый сервер (модуль knowledge: Wikipedia → веб).
        // ТОЛЬКО в начале фразы, чтобы не ловить такие вопросы посреди
        // обычного разговора; запрос уходит в сервер целиком.
        //
        // v2: фразы-намерения «копни глубже» (сервер v24, модуль news_deep):
        // «что случилось с долларом» читает свежую статью по теме,
        // «подробнее про вторую новость» — новость №2 из дайджеста ЦЕЛИКОМ,
        // «новости про Байкал» — тематический поиск с чтением статей.
        // Запрос уходит в сервер ЦЕЛИКОМ (ParseCommandAndGetKeyword эти
        // префиксы не вырезает), тему сервер выделит сам.
        // Голые «расскажи подробнее» (без «про») не перехватываем —
        // пусть Эмма продолжает свой рассказ из контекста.
        static const std::vector<std::string> google_question_prefixes = {
            "что такое", "что значит", "что означает",
            "кто такой", "кто такая", "кто такие",
            "где находится", "где расположен", "сколько стоит",
            "что случилось", "что происходит", "что произошло",
            "что за история", "подробнее про", "расскажи подробнее про",
            "новости про", "новость про"
        };
        for (const auto& var : google_prefixes) {
            if (starts_with_prefix(text_heard_trimmed, var)) {
                is_google = true;
                break;
            }
        }
        if (!is_google) {
            for (const auto& var : google_word_only) {
                if (contains_word(text_heard_trimmed, var)) {
                    is_google = true;
                    break;
                }
            }
        }
        if (!is_google) {
            for (const auto& var : google_question_prefixes) {
                if (starts_with_prefix(text_heard_trimmed, var)) {
                    is_google = true;
                    break;
                }
            }
        }
        if (is_google) user_command = "google";

        // ---- call ----
        if (user_command.empty()) {
            static const std::vector<std::string> call_words = {
                "позови", "вызови", "переключись", "call", "switch", "верни"
            };
            bool has_call_word = false;
            for (const auto& w : call_words) {
                if (contains_word(text_heard_trimmed, w)) {
                    has_call_word = true;
                    break;
                }
            }
            if (has_call_word) {
                 std::string bot_name_lower = LowerCase(default_bot_name);
                 std::string bot_name_accusative = bot_name_lower;
                 if (!bot_name_lower.empty()) {
                     // WHY: back() возвращает последний БАЙТ, а не UTF-8 символ.
                     // Для "эмма" это 0xB0 (второй байт UTF-8), условие last == 'a'
                     // никогда не срабатывает. Используем utf8_last_char() для
                     // корректной работы с кириллицей.
                     std::string last_char = utf8_last_char(bot_name_lower);
                     if (last_char == "а" || last_char == "я") {
                         // Удаляем последний UTF-8 символ (1-4 байта)
                         size_t last_char_len = last_char.size();
                         bot_name_accusative = bot_name_lower.substr(0, bot_name_lower.size() - last_char_len);
                         bot_name_accusative += "у";
                     }
                     else if (last_char == "н" || last_char == "р" || last_char == "л" ||
                             last_char == "м" || last_char == "в" || last_char == "д" ||
                             last_char == "т" || last_char == "с" || last_char == "к" ||
                             last_char == "п" || last_char == "б" || last_char == "з" ||
                             last_char == "г" || last_char == "х" || last_char == "ж" ||
                             last_char == "ш" || last_char == "щ" || last_char == "ч" ||
                             last_char == "ц" || last_char == "ф") {
                         bot_name_accusative += "а";
                     }
                 }
                    // Расширенный поиск имени: проверяем именительный и винительный
                    // падежи, а также короткие формы (первые 3 символа).
                    // Это повышает надёжность распознавания команды переключения.
                    bool name_found = false;
                    if (contains_word(text_heard_trimmed, bot_name_lower) ||
                        contains_word(text_heard_trimmed, bot_name_accusative)) {
                        name_found = true;
                    }
                    // Короткая форма: первые 3 СИМВОЛА имени (если >= 3).
                    // WHY: substr(0, 3) резал по БАЙТАМ — для кириллицы
                    // «эмма» давал «э» + полбайта «м», contains_word не
                    // совпадал никогда, ветка была мёртвой.
                    if (!name_found && bot_name_lower.size() >= 3) {
                        std::string short_form = utf8_substr(bot_name_lower, 0, 3);
                        if (contains_word(text_heard_trimmed, short_form)) {
                            name_found = true;
                        }
                    }
                    if (name_found) {
                        user_command = "call_default";
                    }
            }
        }

        // ---- regenerate ----
        if (user_command.empty()) {
            static const std::vector<std::string> regen_words = {
                "перегенерируй",
                "перегенерировать", "regenerate"
            };
            for (const auto& w : regen_words) {
                if (contains_word(text_heard_trimmed, w)) {
                    user_command = "regenerate";
                    break;
                }
            }
        }

        // ---- repeat ----
        if (user_command.empty()) {
            static const std::vector<std::string> repeat_words = { "повтори", "repeat" };
            for (const auto& w : repeat_words) {
                if (contains_word(text_heard_trimmed, w)) {
                    user_command = "repeat";
                    break;
                }
            }
        }

        // ---- delete ----
        if (user_command.empty()) {
            static const std::vector<std::string> delete_words = {
                "удали", "удалить", "delete", "remove", "erase"
            };
            for (const auto& w : delete_words) {
                if (contains_word(text_heard_trimmed, w)) {
                    user_command = "delete";
                    break;
                }
            }
        }

        // ---- reset ----
        if (user_command.empty()) {
            static const std::vector<std::string> reset_words = {
                "сброс", "сбросить", "reset"
            };
            for (const auto& w : reset_words) {
                if (contains_word(text_heard_trimmed, w)) {
                    user_command = "reset";
                    break;
                }
            }
        }

        // WHY: «удалить»/«сбросить»/«перегенерируй» — частотные слова
        // обычной речи («как удалить приложение»). При совпадении внутри
        // фразы delete резал последний обмен, reset — весь контекст, и обе
        // команды обходили rate-limit (is_high_priority). Теперь
        // разрушающие команды распознаются, только когда фраза СОСТОИТ из
        // команды (до 4 слов — как у «стоп», 11.1).
        if (user_command == "reset" || user_command == "delete" ||
            user_command == "regenerate") {
            int cmd_words = 1;
            for (size_t ci = 1; ci < text_heard_trimmed.size(); ++ci) {
                if (text_heard_trimmed[ci] == ' ' &&
                    text_heard_trimmed[ci - 1] != ' ') cmd_words++;
            }
            if (cmd_words > 4) user_command.clear();
        }

        // Ограничение частоты команд.
        if (!user_command.empty() && !new_command_allowed) {
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - last_command_time).count();
            if (elapsed >= 2) new_command_allowed = 1;
        }

        // ====================================================================
        // 23.13. ОБРАБОТЧИКИ КОМАНД
        // ====================================================================
        // Каждая команда обрабатывается своим блоком. После — continue.
        // Исключение: regenerate проваливается в 23.14 (генерация).
        // Все команды, меняющие состояние хода, вызывают
        // clear_pending_and_snapshot() — единая точка сброса (И4).
        // google — только clear_snapshot_only() (D1);
        // repeat — не сбрасывает ничего (D2).
        // C4: перед enqueue_tts команды очищают g_last_tts_text, чтобы
        //     «повтори» не озвучил предыдущий ответ.
        //
        // WHY: is_high_priority объявляется ПЕРВЫМ — до любого
        //      использования. Раньше объявление стояло ниже блока
        //      сброса TTS-флагов, и cl.exe выдавал C2065
        //      (необъявленный идентификатор) на строке с is_high_priority.
        bool is_high_priority =
            (user_command == "reset" || user_command == "delete" ||
             user_command == "regenerate");

        // WHY: g_tts_muted/g_cancel_tts_requests сбрасываются ТОЛЬКО для
        //      команд, которые РЕАЛЬНО будут обработаны. Раньше сброс шёл
        //      для любой распознанной команды, ещё ДО проверки
        //      (is_high_priority || new_command_allowed). Если команда
        //      отбрасывалась по new_command_allowed, "стоп" (g_tts_muted = true)
        //      отменялся необработанной командой — TTS снова включался.
        if (!user_command.empty() && (is_high_priority || new_command_allowed ||
                                user_command == "google")) {
            g_tts_muted.store(false);
            g_cancel_tts_requests.store(false);
            std::string dummy; allow_xtts_file(dummy, 1);
        }

        // ---- google ----
        // Найденные данные попадают в КОНТЕКСТ хода (turn_search_* → 23.15):
        // Эмма видит их как часть реплики и отвечает сама. Сырой ответ
        // сервера в TTS больше не идёт. D1 сохранён: эпоха хода не меняется,
        // речь, накопленная во время HTTP, не теряется.
        // WHY без rate-limit: google не меняет контекст и состояние хода (D1).
        // Отказ при new_command_allowed == 0 превращал «погугли X» в обычную
        // генерацию без данных сервера — Эмма отвечала «из головы»
        // (тихая галлюцинация курса). Остальные команды ограничены как раньше.
        if (user_command == "google") {
            g_command_in_progress.store(true);
            std::string query = ParseCommandAndGetKeyword(text_heard_trimmed, "google");
            trim(query);
            if (!query.empty()) {
                show_user_replica(text_heard, "google", user_input_from_keyboard);
                turn_replica_printed = true;
                std::string url = params.google_url + "google?q=" + UrlEncode(query);
                std::string google_resp = send_curl(url);
                std::string digest = make_search_digest(google_resp,
                                        search_query_wants_numbers(query));
                // Данные — в контекст этого хода. TTS здесь не вызываем:
                // ответ сформирует сама Эмма в 23.14/23.15.
                turn_search_query = query;
                turn_search_data = digest;
                turn_has_search = true;
                turn_search_is_news = digest_is_news(digest);
                // Кэш для regen этого хода (22.34.1 → 23.13 regen).
                last_search_query = query;
                last_search_data = digest;
                if (params.verbose) {
                    fprintf(stderr, "[Search] запрос='%s', данных=%zu симв.\n",
                            query.c_str(), digest.size());
                }
            }
            new_command_allowed = 0;
            last_command_time = std::chrono::steady_clock::now();
            clear_snapshot_only();
            // WHY: guarded clear — та же защита, что в 23.14/23.17.
            // Если пользователь уже заговорил поверх google-HTTP,
            // слепой audio.clear() стирал начало фразы из кольцевого
            // буфера — Whisper распознавал «со второго слова».
            if (!g_speech_active.load()) audio.clear();
            g_command_in_progress.store(false);
            if (query.empty()) {
                // Пустой запрос — тихо ждём следующей реплики (как раньше).
                g_bot_state.store(BotState::IDLE);
                g_interrupt_reason.store(InterruptReason::NONE);
                g_interrupt_processed.store(false);
                update_console_title(current_bot_name, "Listening");
                fflush(stdout);
                print_user_prompt(params.person);
                continue;
            }
            // Проваливаемся в 23.14: «погугли …» идёт как обычный ход,
            // к реплике прицепятся найденные данные (23.15).
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            user_command.clear();
        }

        // ---- call_default ----
        // «Верни Эмму» / «позови Эмму»: пересборка контекста от базовой
        // персоны. Персонаж один, имена и антипромпты неизменны — команда
        // работает как «якорь»: сбрасывает эпоху хода и собирает KV заново
        // из default_prompt (системный блок + --gender-hint).
        if (user_command == "call_default" && (is_high_priority || new_command_allowed)) {
            g_command_in_progress.store(true);
            clear_pending_and_snapshot();

            std::string status = "call " + LowerCase(current_bot_name);
            show_user_replica(text_heard, status, user_input_from_keyboard);

            g_reset_in_progress.store(true);
            bool rebuild_ok = rebuild_kv_from_current_prompt();
            g_reset_in_progress.store(false);
            g_reset_cv.notify_all();

            if (!rebuild_ok) {
                fprintf(stderr, "[call_default] ERROR: KV rebuild failed\n");
                g_command_in_progress.store(false);
                print_user_prompt(params.person);
                continue;
            }

            // C4: очищаем g_last_tts_text перед enqueue.
            { std::lock_guard<std::mutex> lock(g_last_tts_mutex); g_last_tts_text.clear(); }
            enqueue_tts(make_tts_req("Слушаю"));
            update_console_title(current_bot_name, "Listening");
            fflush(stdout);
            new_command_allowed = 0;
            last_command_time = std::chrono::steady_clock::now();
            audio.clear();
            g_bot_state.store(BotState::IDLE);
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            g_command_in_progress.store(false);
            print_user_prompt(params.person);
            continue;
        }

        // ---- regenerate ----
        // Откатываем embd_inp до n_past_prev (до user turn), восстанавливаем
        // text_heard = text_heard_prev. Ставим g_regen_pending — первый
        // токен следующего хода будет взят из smpl_regen (temp+0.5f),
        // чтобы ответ отличался от предыдущего.
        if (user_command == "regenerate" && (is_high_priority || new_command_allowed)) {
            g_command_in_progress.store(true);
            clear_pending_and_snapshot();

            std::string dummy;
            allow_xtts_file(dummy, 0);
            g_cancel_tts_requests.store(true);
            clear_tts_queue();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            new_command_allowed = 0;
            last_command_time = std::chrono::steady_clock::now();

            bool rollback_success = false;
            // П2: откат имеет смысл ТОЛЬКО при живом text_heard_prev.
            // Все ветки 23.16.5 (K-shift, iSWA-truncate, оба fallback)
            // очищают text_heard_prev и сдвигают/клампят past_prev_arr,
            // из-за чего граница перестаёт соответствовать началу хода.
            // Откат по такой границе: (1) молча удаляет из KV последний
            // обмен, хотя восстановить реплику нечем; (2) при клампе
            // границы в удалённый кусок оставляет контекст без
            // <|eot_id|> — И2; (3) оставляет g_regen_pending=true, и
            // первый токен СЛЕДУЮЩЕГО хода сэмплируется из smpl_regen
            // (temp+0.5). Пустой text_heard_prev — точный признак
            // «граница невалидна»: 23.14 кладёт туда только непустые
            // реплики, очищает — только 23.16.5. При непустом тексте
            // граница гарантированно настоящая (закрыта eot).
            // past_prev_arr при отказе НЕ трогаем — граница ещё нужна
            // команде delete, которая корректна и по сдвинутой границе
            // (она закрывает turn через D3).
            if (!past_prev_arr.empty() && !text_heard_prev.empty()) {
                n_past_prev = past_prev_arr.back();
                int rollback_num = static_cast<int>(embd_inp.size()) - n_past_prev;
                if (rollback_num > 0 && rollback_num <= static_cast<int>(embd_inp.size())) {
                    // Сначала seq_rm по ЦЕЛЕВОЙ позиции, потом усечение
                    // embd_inp — тот же порядок, что в антипромптах/seqrep
                    // (И1). Для Saiga seq_rm всегда успешен, но шаблон
                    // выровнен под любые модели (iSWA).
                    bool rm_ok = false;
                    {
                        std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                        llama_context* active = g_ctx_llama_atomic.load();
                        if (active) {
                            rm_ok = llama_memory_seq_rm(llama_get_memory(active), 0,
                                static_cast<int>(embd_inp.size()) - rollback_num, -1);
                        }
                    }
                    if (rm_ok) {
                        embd_inp.erase(embd_inp.end() - rollback_num, embd_inp.end());
                        n_past = static_cast<int>(embd_inp.size());
                        n_session_consumed = n_past;
                        if (!path_session.empty()) {
                            if (session_tokens.size() > embd_inp.size())
                                session_tokens.resize(embd_inp.size());
                        }
                        text_heard = text_heard_prev;
                        trim(text_heard);
                        rollback_success = true;
                        // WHY: pop_back только при УСПЕХЕ. Раньше граница
                        // удалялась ДО валидации: при отказе regen команда
                        // delete теряла эту границу навсегда, вопреки
                        // комментарию «при отказе НЕ трогаем».
                        past_prev_arr.pop_back();
                        g_regen_pending.store(true);
                    }
                }
            }

            g_cancel_tts_requests.store(false);
            { std::string dummy2; allow_xtts_file(dummy2, 1); }
            g_bot_state.store(BotState::IDLE);
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            g_command_in_progress.store(false);

            if (!rollback_success || text_heard.empty()) {
                show_user_replica(text_heard, "regen", user_input_from_keyboard);
                print_replica(C_BOT, current_bot_name,
                    "Нечего переделывать — история усечена", "");
                // C4: очищаем g_last_tts_text перед enqueue — «повтори» после
                // отказа regen не должно озвучивать старый ответ.
                { std::lock_guard<std::mutex> lock(g_last_tts_mutex); g_last_tts_text.clear(); }
                enqueue_tts(make_tts_req("Нечего переделывать — история усечена"));
                audio.clear();
                print_user_prompt(params.person);
                continue;
            }

            // «Погугли»-ход при regen: текст user turn — команда «погугли …»,
            // данные сервера жили только в turn_search_* прошлой итерации.
            // Без повторной инъекции модель ответит на голую команду и начнёт
            // выдумывать. Кэш 22.34.1 возвращает ровно те же данные (включая
            // честный отказ, если сервер тогда молчал). Запрос извлекаем из
            // восстановленного text_heard, а не из text_heard_trimmed —
            // в нём сейчас слово «перегенерируй».
            {
                std::string regen_lower = LowerCase(text_heard);
                trim(regen_lower);
                bool regen_is_google = false;
                for (const auto& var : google_prefixes) {
                    if (starts_with_prefix(regen_lower, var)) {
                        regen_is_google = true;
                        break;
                    }
                }
                if (!regen_is_google) {
                    for (const auto& var : google_word_only) {
                        if (contains_word(regen_lower, var)) {
                            regen_is_google = true;
                            break;
                        }
                    }
                }
                // Вопросы-знания («что такое …») тоже ходили в сервер (23.12) —
                // иначе regen такого хода отвечал без данных, из головы.
                if (!regen_is_google) {
                    for (const auto& var : google_question_prefixes) {
                        if (starts_with_prefix(regen_lower, var)) {
                            regen_is_google = true;
                            break;
                        }
                    }
                }
                if (regen_is_google) {
                    turn_search_query = ParseCommandAndGetKeyword(regen_lower, "google");
                    trim(turn_search_query);
                    turn_search_data = last_search_data;
                    turn_has_search = true;
                    turn_search_is_news = digest_is_news(turn_search_data);
                }
            }
            show_user_replica(text_heard, "regen", user_input_from_keyboard);
            display_text_for_ui = text_heard;
            force_speak = false;
            // Проваливаемся в 23.14 (генерация).
        }

        // ---- repeat ----
        // D2: repeat не вызывает ни clear_pending_and_snapshot, ни
        //     clear_snapshot_only — он не меняет эпоху хода.
        // C5: repeat заменяет g_last_tts_text и вызывает enqueue_tts с
        //     update_last=false, чтобы не дублировать.
        if (user_command == "repeat" && (is_high_priority || new_command_allowed)) {
            g_command_in_progress.store(true);
            std::string last_text;
            {
                std::lock_guard<std::mutex> lock(g_last_tts_mutex);
                last_text = g_last_tts_text;
            }
            show_user_replica(text_heard, "repeat", user_input_from_keyboard);
            if (!last_text.empty()) {
                print_replica(C_BOT, current_bot_name, last_text, "tts");
                {
                    std::lock_guard<std::mutex> lock(g_last_tts_mutex);
                    g_last_tts_text = last_text;  // заменяем, не добавляем
                }
                enqueue_tts(make_tts_req(last_text), /*update_last=*/false);
            }
            else {
                print_replica(C_BOT, current_bot_name, "Нечего повторять", "");
                // C4: очищаем g_last_tts_text перед enqueue — пустой «повтори»
                // не должен оставлять старый текст под следующий «повтори».
                { std::lock_guard<std::mutex> lock(g_last_tts_mutex); g_last_tts_text.clear(); }
                enqueue_tts(make_tts_req("Нечего повторять"));
            }
            new_command_allowed = 0;
            last_command_time = std::chrono::steady_clock::now();
            audio.clear();
            g_bot_state.store(BotState::IDLE);
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            g_command_in_progress.store(false);
            print_user_prompt(params.person);
            continue;
        }

        // ---- delete ----
        // D3: после отката вызываем close_assistant_turn, чтобы модель
        //     не продолжила с середины удалённого ответа.
        // C4: очищаем g_last_tts_text перед enqueue.
        if (user_command == "delete" && (is_high_priority || new_command_allowed)) {
            g_command_in_progress.store(true);
            clear_pending_and_snapshot();

            show_user_replica(text_heard, "del", user_input_from_keyboard);
            if (!past_prev_arr.empty()) {
                n_past_prev = past_prev_arr.back();
                bool delete_ok = false;
                int rollback_num = static_cast<int>(embd_inp.size()) - n_past_prev;
                if (rollback_num > 0 && rollback_num <= static_cast<int>(embd_inp.size())) {
                    // Сначала seq_rm по ЦЕЛЕВОЙ позиции (И1), потом усечение
                    // embd_inp. close_assistant_turn — только после усечения:
                    // он декодирует <|eot_id|> на позиции n_past.
                    bool rm_ok = false;
                    {
                        std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                        llama_context* active = g_ctx_llama_atomic.load();
                        if (active) {
                            rm_ok = llama_memory_seq_rm(llama_get_memory(active), 0,
                                static_cast<int>(embd_inp.size()) - rollback_num, -1);
                        }
                    }
                    if (rm_ok) {
                        // WHY: граница consumed только когда KV реально
                        // откатился. Снятие до валидации уничтожало её при
                        // отказе, и следующий «удали» бил по более раннему
                        // обмену. Порядок тот же, что уже принят в regen.
                        past_prev_arr.pop_back();
                        embd_inp.erase(embd_inp.end() - rollback_num, embd_inp.end());
                        n_past = static_cast<int>(embd_inp.size());
                        n_session_consumed = n_past;
                        if (!path_session.empty()) {
                            if (session_tokens.size() > embd_inp.size())
                                session_tokens.resize(embd_inp.size());
                        }
                        {
                            std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                            llama_context* active = g_ctx_llama_atomic.load();
                            if (active) {
                                // D3: закрываем assistant turn, чтобы модель
                                // не продолжила с середины удалённого ответа.
                                close_assistant_turn(active);
                            }
                        }
                        delete_ok = true;
                    }
                }
                last_command_time = std::chrono::steady_clock::now();
                new_command_allowed = 0;
                // C4: очищаем g_last_tts_text перед enqueue.
                { std::lock_guard<std::mutex> lock(g_last_tts_mutex); g_last_tts_text.clear(); }
                // WHY: команда уже потреблена — реплика показана со статусом
                // [del]. «Удалено» вне ветки rm_ok было ложным подтверждением
                // (в KV ничего не удалено), а при rollback_num == 0 не
                // звучало вообще ничего — пауза выглядела как зависание.
                enqueue_tts(make_tts_req(delete_ok ? "Удалено" : "Нечего удалять"));
            }
            else {
                // C4: очищаем g_last_tts_text перед enqueue.
                { std::lock_guard<std::mutex> lock(g_last_tts_mutex); g_last_tts_text.clear(); }
                enqueue_tts(make_tts_req("Нечего удалять"));
            }
            audio.clear();
            g_bot_state.store(BotState::IDLE);
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            fflush(stdout);
            g_command_in_progress.store(false);
            print_user_prompt(params.person);
            continue;
        }

        // ---- reset ----
        // Полная переинициализация контекста: освобождаем ctx_llama,
        // создаём заново, декодируем current_prompt.
        // C4: очищаем g_last_tts_text перед enqueue.
        if (user_command == "reset" && (is_high_priority || new_command_allowed)) {
            g_command_in_progress.store(true);
            clear_pending_and_snapshot();
            g_reset_in_progress.store(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            std::string dummy;
            allow_xtts_file(dummy, 0);
            g_cancel_tts_requests.store(true);
            clear_tts_queue();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            show_user_replica(text_heard, "reset", user_input_from_keyboard);
            if (g_bot_state.load() == BotState::GENERATING) {
                g_interrupt_reason.store(InterruptReason::MANUAL_STOP);
                g_interrupt_processed.store(true);
                g_bot_state.store(BotState::IDLE);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            {
                std::unique_lock<std::shared_mutex> wlock(g_llama_rw_mutex);

                llama_batch_free(batch);
                // WHY: обнуляем batch после освобождения. llama_batch_free
                // освобождает пять массивов (token, pos, n_seq_id, seq_id,
                // logits), но НЕ обнуляет указатели на них. Если
                // llama_init_from_model ниже вернёт nullptr (например, не
                // хватило VRAM при загрузке крупной модели), мы выйдем из
                // run() через break, минуя строку
                // batch = llama_batch_init(params.batch_size, 0, 1).
                // Тогда в 24.7 сработает повторный llama_batch_free(batch)
                // на уже освобождённых указателях — double free, undefined
                // behavior. Обнуление структуры делает повторный вызов
                // безопасным no-op (free(nullptr) допустим по стандарту C).
                batch = {};
                g_ctx_llama_atomic.store(nullptr);
                if (ctx_llama) {
                    llama_free(ctx_llama);
                    ctx_llama = nullptr;
                }
                ctx_llama = llama_init_from_model(model_llama, lcparams);
                if (!ctx_llama) {
                    fprintf(stderr, "%s : ERROR: Failed to reinitialize "
                            "llama context on reset\n", __func__);
                    g_ctx_llama_atomic.store(nullptr);
                    g_reset_in_progress.store(false);
                    g_reset_cv.notify_all();
                    g_command_in_progress.store(false);
                    g_shutting_down.store(true);
                    is_running = false;
                    break;
                }
                g_ctx_llama_atomic.store(ctx_llama);
                batch = llama_batch_init(params.batch_size, 0, 1);
                // WHY: llama_batch_init может вернуть структуру с
                // nullptr-указателями при нехватке памяти. Без проверки
                // следующий llama_decode даст segfault.
                if (!batch.token) {
                    fprintf(stderr, "%s : ERROR: llama_batch_init failed "
                            "(OOM, batch_size=%d)\n", __func__, params.batch_size);
                    g_reset_in_progress.store(false);
                    g_reset_cv.notify_all();
                    g_command_in_progress.store(false);
                    g_shutting_down.store(true);
                    is_running = false;
                    break;
                }
                embd_inp.clear();
                auto append_reset = [&](const std::string& part, bool parse_special) {
                    if (part.empty()) return;
                    std::vector<llama_token> toks =
                        llama_tokenize_ex(ctx_llama, part, /*add_special=*/false, parse_special);
                    embd_inp.insert(embd_inp.end(), toks.begin(), toks.end());
                };
                append_reset(preset_d.sys_prefix, true);
                append_reset(current_prompt, false);
                append_reset(preset_d.sys_suffix, true);

                ensure_bos_in_prompt(embd_inp, ctx_llama, vocab_llama,
                                     add_bos_token, preset_d);

                if (embd_inp.empty()) {
                    fprintf(stderr, "%s : ERROR: Prompt size invalid\n", __func__);
                    g_reset_in_progress.store(false);
                    g_reset_cv.notify_all();
                    g_command_in_progress.store(false);
                    g_shutting_down.store(true);
                    is_running = false;
                    break;
                }
                size_t total = embd_inp.size();
                size_t offset = 0;
                bool decode_failed = false;
                while (offset < total) {
                    size_t chunk = std::min(
                        static_cast<size_t>(params.batch_size),
                        total - offset);
                    batch.n_tokens = static_cast<int>(chunk);
                    for (size_t i = 0; i < chunk; i++) {
                        batch.token[i] = embd_inp[offset + i];
                        batch.pos[i] = static_cast<int>(offset + i);
                        batch.n_seq_id[i] = 1;
                        batch.seq_id[i][0] = 0;
                        batch.logits[i] = ((offset + i) == total - 1) ? 1 : 0;
                    }
                    if (llama_decode(ctx_llama, batch)) {
                        fprintf(stderr, "%s : failed to decode after reset\n", __func__);
                        decode_failed = true;
                        break;
                    }
                    offset += chunk;
                }
                if (decode_failed) {
                    g_reset_in_progress.store(false);
                    g_reset_cv.notify_all();
                    g_command_in_progress.store(false);
                    g_shutting_down.store(true);
                    is_running = false;
                    break;
                }
            }
            n_past = static_cast<int>(embd_inp.size());
            n_session_consumed = n_past;
            recalc_n_keep(static_cast<int>(embd_inp.size()));
            session_tokens = embd_inp;
            text_heard = "";
            text_heard_trimmed = "";

            past_prev_arr.clear();
            text_heard_prev.clear();
            g_transcription_count.store(0);

            g_tts_muted.store(false);
            g_cancel_tts_requests.store(false);

            // C4: очищаем g_last_tts_text перед enqueue.
            { std::lock_guard<std::mutex> lock(g_last_tts_mutex); g_last_tts_text.clear(); }
            enqueue_tts(make_tts_req("Контекст сброшен"));

            { std::string dummy2; allow_xtts_file(dummy2, 1); }
            g_reset_in_progress.store(false);
            g_reset_cv.notify_all();
            audio.clear();
            g_bot_state.store(BotState::IDLE);
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            fflush(stdout);
            g_command_in_progress.store(false);
            print_user_prompt(params.person);
            continue;
        }

        // ====================================================================
        // 23.14. НАЧАЛО ГЕНЕРАЦИИ LLaMA
        // ====================================================================
        // Сюда попадаем либо после обычного user turn, либо после regen
        // (force_speak == false), либо после auto-continue (force_speak == true).
        //
        // Инварианты:
        //   • При !force_speak: text_heard_prev = text_heard, в past_prev_arr
        //     пушится текущий n_past (для будущего delete/regen).
        //   • При force_speak: user turn НЕ добавляется (23.15), embd остаётся
        //     пустым, генерируем продолжение.
        //   • C1: очищаем g_last_tts_text в начале хода (И3).
        //   • E3: если был barge-in, но auto-continue не сработал (пользователь
        //     заговорил), вызываем close_assistant_turn, чтобы модель не
        //     продолжила с середины прерванного ответа. Snapshot очищается.
        int tokens_in_reply = 0;
        llama_start_generation_time = 0.0;
        llama_start_time = get_current_time_ms();

        // C1: очистка g_last_tts_text в начале хода.
        // enqueue_tts накапливает между ходами; без очистки repeat после
        // 2-3 ходов озвучит всю речь. Очищаем до первого enqueue нового
        // хода. Очередь TTS не трогается.
        {
            std::lock_guard<std::mutex> lock(g_last_tts_mutex);
            g_last_tts_text.clear();
        }

        if (g_tts_muted.load()) {
            g_tts_muted.store(false);
            g_cancel_tts_requests.store(false);
            std::string dummy;
            allow_xtts_file(dummy, 1);
        }

        // E3: barge-in без auto-continue. Snapshot был сохранён в 23.16.1,
        // но пользователь заговорил — auto-continue не сработал. embd_inp
        // содержит незакрытый assistant turn. Закрываем перед новым
        // user turn. Snapshot очищается, чтобы не «протёк» в следующую эпоху.
        if (!force_speak) {
            // WHY: новый user turn отменяет «горячий первый токен» regen.
            // Флаг мог остаться true, если прошлый regen-ход был прерван
            // до первого токена (barge-in с рассинхронизированным
            // snapshot, где close не потребовался). Без сброса следующий
            // вопрос начинался бы с temp+0.5. Порядок безопасен: сам
            // regen ставит флаг РАНЬШЕ этого места (23.13) и проваливается
            // сюда с user_command == "regenerate" — его семантику не
            // трогаем; auto-continue проходит мимо (force_speak == true).
            if (user_command != "regenerate") {
                g_regen_pending.store(false);
            }
            bool need_close = false;
            {
                std::lock_guard<std::mutex> lock(g_saved_generation_mutex);
                need_close = g_saved_was_interrupted;
                if (need_close) {
                    g_saved_was_interrupted = false;
                    g_saved_embd_inp.clear();
                    g_saved_n_past = 0;
                    g_saved_timestamp = 0.0;
                }
            }
            if (need_close) {
                std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                llama_context* active = g_ctx_llama_atomic.load();
                if (active) close_assistant_turn(active);
            }
        }

        if (!force_speak) {
            if (text_heard.empty()) {
                // WHY: guarded clear — не срезаем начало фразы, которую
                // пользователь уже начал говорить (см. 23.17).
                if (!g_speech_active.load()) audio.clear();
                { std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex); g_hotkey_pressed = ""; }
                continue;
            }
            trim(text_heard);
            text_heard_prev = text_heard;

            n_past_prev = static_cast<int>(embd_inp.size());
            past_prev_arr.push_back(static_cast<int>(embd_inp.size()));
            if (past_prev_arr.size() > MAX_PAST_PREV_SIZE)
                past_prev_arr.erase(past_prev_arr.begin());

            // turn_replica_printed: реплику для хода «погугли» уже напечатал
            // блок google (23.13, статус [google]) — повторно не печатаем.
            if (user_command != "regenerate" && !turn_replica_printed) {
                show_user_replica(text_heard, "", user_input_from_keyboard);
            }
        }
        force_speak = false;

        update_console_title(current_bot_name, "Generating...");
        g_bot_state.store(BotState::GENERATING);

        // ====================================================================
        // 23.15. ФОРМИРОВАНИЕ ПРОМПТА
        // ====================================================================
        // При !force_speak: user_prefix + sanitize_user_text(text_heard)
        //   + user_suffix + bot_prefix.
        // При force_speak: embd пуст (генерируем продолжение).
        //
        // sanitize_user_text удаляет:
        //   • <|...|> — спецтокены;
        //   • "Имя:" в начале строк — защита от вставки диалога.
        //
        // Динамическая системная справка о дате/времени добавляется в
        // safe_user_text перед отправкой. Это единственный способ дать
        // модели актуальные дату/время: промпт содержит правило
        // («используй справку, не угадывай»), а значения приходят здесь.
        {
            embd.clear();

            if (!force_speak) {
                std::string safe_user_text = sanitize_user_text(text_heard);

                // Справка о времени добавляется ТОЛЬКО когда пользователь
                // действительно спрашивает про время/дату. Иначе она
                // накапливается в KV на каждом ходе, и модель начинает
                // «попугайничать» — упоминать время в каждом ответе.
                // Это не «глупость модели», а буквальное следование
                // сильному повторяющемуся паттерну в контексте.
                bool user_asks_time = false;
                {
                    std::string th = LowerCase(text_heard);
                    static const std::vector<std::string> time_triggers = {
                        "время", "час", "дата", "число", "день", "сегодня",
                        "который час", "сколько времени", "какой сегодня",
                        "какое сегодня", "какое число",
                        "time", "date", "today", "now", "clock"
                    };
                    for (const auto& t : time_triggers) {
                        // WHY: подстрочный find ловил "час" внутри "сейчас"/"часть"
                        // и "день" внутри "деньги". Справка вставлялась в каждый
                        // второй user turn, копилась в KV, и модель начинала
                        // воспроизводить дату как повторяющийся паттерн.
                        // contains_word (23.12) проверяет границы слова с учётом
                        // UTF-8: кириллица считается словесным символом.
                        if (contains_word(th, t)) {
                            user_asks_time = true;
                            break;
                        }
                    }
                }

                if (user_asks_time) {
                    // Передаём модели актуальные локальные дату и время.
                    const std::time_t t_now = std::time(nullptr);
                    std::tm tm_local_now{};
                    bool time_ok = false;

                #ifdef _WIN32
                    time_ok = (localtime_s(&tm_local_now, &t_now) == 0);
                #else
                    time_ok = (localtime_r(&t_now, &tm_local_now) != nullptr);
                #endif

                    if (time_ok) {
                        static const char* months_ru[] = {
                            "января", "февраля", "марта", "апреля", "мая", "июня",
                            "июля", "августа", "сентября", "октября", "ноября", "декабря"
                        };

                        static const char* weekdays_ru[] = {
                            "воскресенье", "понедельник", "вторник", "среда",
                            "четверг", "пятница", "суббота"
                        };

                        char datetime_buffer[256];

                        std::snprintf(
                            datetime_buffer,
                            sizeof(datetime_buffer),
                            "%d %s %d года, %s, %02d:%02d",
                            tm_local_now.tm_mday,
                            months_ru[tm_local_now.tm_mon],
                            tm_local_now.tm_year + 1900,
                            weekdays_ru[tm_local_now.tm_wday],
                            tm_local_now.tm_hour,
                            tm_local_now.tm_min
                        );

                        // Улучшенная справка о времени с явной инструкцией
                        // не упоминать время без прямого вопроса.
                        safe_user_text =
                            std::string(
                                "[Системная справка — актуальные локальные дата и время: "
                            ) + datetime_buffer +
                            ". Это достоверные текущие значения. Используй их ТОЛЬКО "
                            "если пользователь прямо спрашивает про время или дату. "
                            "НЕ упоминай время и дату без прямого вопроса. "
                            "НЕ произноси эту справку как часть ответа.]\n"
                            "Реплика пользователя: " + safe_user_text;
                        }
                }

                // Результаты «погугли» → в user turn. Эмма не знает про
                // поисковый сервер: она видит найденное как часть реплики
                // {0} и отвечает сама, как в обычном разговоре. Если данных
                // нет — честно скажет, что не нашла.
                if (turn_has_search) {
                    if (turn_search_data.empty()) {
                        safe_user_text += "\n[Данные по запросу «" + turn_search_query
                            + "» получить не удалось. Скажи об этом коротко.]";
                    } else if (turn_search_is_news) {
                        // Новости: НЕ зачитывать список дословно и официально.
                        // Живой пересказ 3-5 самых интересных сюжетов своими
                        // словами, как подруга делится свежими слухами.
                        safe_user_text += "\n[Это свежие новости из интернета: "
                            + turn_search_data
                            + ". НЕ зачитывай их списком и дословно. Перескажи "
                            "3-5 самых интересных сюжетов своими словами: живым "
                            "разговорным тоном, от себя, с эмоцией и своим "
                            "мнением, без номеров и без «новость номер…». Цифры, "
                            "имена и названия передавай точно, ничего не "
                            "выдумывай. Если данные кончаются многоточием …, не "
                            "сочиняй продолжение списка — предложи погуглить ещё.]";
                    } else {
                        safe_user_text += "\n[Найдено в интернете по запросу «"
                            + turn_search_query + "»: " + turn_search_data
                            + ". Это данные живого поиска: отвечай по ним на "
                            "вопрос пользователя своими словами, как умный "
                            "помощник, а не как диктор с докладом. Цифры, имена "
                            "и названия передавай точно, не меняй и не округляй, "
                            "ничего не придумывай. Не упоминай, что данные "
                            "откуда-то получены. Если данные кончаются "
                            "многоточием …, не сочиняй продолжение.]";
                    }
                    turn_has_search = false;
                    turn_search_data.clear();
                    turn_search_query.clear();
                    turn_search_is_news = false;
                }

                auto append_part = [&](const std::string& part, bool parse_special) {
                    if (part.empty()) return;
                    std::vector<llama_token> part_tokens =
                        llama_tokenize_ex(ctx_llama, part, /*add_special=*/false, parse_special);
                    embd.insert(embd.end(), part_tokens.begin(), part_tokens.end());
                };

            append_part(preset_d.user_prefix, true);
            append_part(safe_user_text, false);
            append_part(preset_d.user_suffix, true);
            // WHY: подсказка о роде НЕ вставляется в user turn на каждом
            // ходу — иначе она копится в KV (10 ходов = 10 копий) и модель
            // воспроизводит повторяющийся паттерн ("срывается на повторы").
            // Единственный якорь рода — системный промпт в 22.22, он
            // защищён n_keep и не копится. Для универсальности (Saiga /
            // Gemma / Mistral) этого достаточно: правило в системной
            // части действует на любую модель.
            append_part(preset_d.bot_prefix, true);
            input_tokens_count = static_cast<int>(embd.size());
            }
            else {
                input_tokens_count = 0;
            }
        }

        { std::string dummy; allow_xtts_file(dummy, 1); }

        float temp_next = params.temp;
        bool regen_first_token = g_regen_pending.load();
        if (regen_first_token && smpl_regen == nullptr) {
            g_regen_pending.store(false);
            regen_first_token = false;
        }
        if (regen_first_token && params.verbose) {
            fprintf(stderr, "[Regen] первый токен из smpl_regen (temp=%.2f)\n",
                    params.temp + 0.5f);
        }
        // WHY: буфер накопления сырых байтов от байтовых токенов.
        // При render=true (патч 2) байтовые токены возвращают один байт.
        // Накапливаем их здесь и извлекаем полные символы через
        // extract_complete_utf8 перед выводом в консоль и в text_to_speak.
        std::string pending_utf8_bytes;
        bool done = false;
        std::string text_to_speak;
        std::string full_response_text;
        int new_tokens = 0;
        std::string tts_smart_buffer;
        bool was_interrupted = false;
        int loop_detection_counter = 0;
        int tokens_since_last_loop = 0;
        int seqrep_counter = 0;
        int loop_check_counter = 0;
        bool bot_prefix_printed = false;
        int empty_iterations = 0;
        std::string last_output_buffer;
        std::string last_output_needle;
        std::string token_accumulator;
        // WHY: накопитель ВИДИМОГО потока (после think-фильтра). В отличие
        // от text_to_speak, он не сбрасывается флашем 23.16.8.8 — антипромпты
        // ("Адам: ", имя бота, stop_words) проверяются по хвосту за весь ход,
        // а не по одному токену. Окно — ANTIPROMPT_WINDOW (см. 23.16.8.7).
        std::string antiprompt_accumulator;

        g_interrupt_processed.store(false);

        // WHY: <think>-буфер вынесен на уровень хода. Сброс — один раз
        // в начале хода, а не в каждой итерации. Иначе разбитый тег
        // (<th + ink>) не накапливается: буфер очищается до прихода
        // второй половины. И между ходами не остаётся остатков.
        bool in_think_block = false;
        std::string think_tag_buffer;
        // WHY: маркер приходит по кускам ("<|eot" + "_id|>"), а проверка
        // stop_strings (23.16.8.3) срабатывает только на ПОЛНОМ совпадении.
        // Пока маркер неполный, он успевал уйти в printf и в TTS — в логе
        // это видно как "».<|eot_id|". Придерживаем хвост, который является
        // НЕПОЛНЫМ префиксом любого антипромпта, до прихода следующего токена.
        // Буфер живёт на уровень хода и ограничен 64 байтами по построению.
        std::string pending_visible_tail;
        auto partial_marker_tail_len = [&](const std::string& buf) -> size_t {
            if (buf.empty()) return 0;
            // 64 байта покрывают самый длинный маркер
            // ("<|start_header_id|>assistant" = 27) с запасом.
            const size_t max_len = std::min(buf.size(), static_cast<size_t>(64));
            for (size_t len = max_len; len > 0; --len) {
                const size_t off = buf.size() - len;
                for (const std::string& m : antiprompts) {
                    // m.size() > len — нужен именно НЕПОЛНЫЙ префикс:
                    // полный маркер уже обработан в 23.16.8.3 / 23.16.8.7.
                    if (m.size() <= len) continue;
                    if (m.compare(0, len, buf, off, len) == 0) return len;
                }
            }
            return 0;
        };
        llama_sampler_reset(smpl);
        llama_sampler_reset(smpl_high_temp);
        if (smpl_regen) llama_sampler_reset(smpl_regen);

        // ====================================================================
        // 23.16. ОСНОВНОЙ ЦИКЛ ГЕНЕРАЦИИ ТОКЕНОВ
        // ====================================================================
        while (true) {
            // --- 23.16.1. ЦЕНТРАЛИЗОВАННАЯ ОБРАБОТКА ПРЕРЫВАНИЯ ---
            // Единственная точка, где чистится TTS-очередь и семафор.
            // При barge-in сохраняем снимок для auto-continue — но ТОЛЬКО
            // если embd_inp.size() == n_past (синхронизировано).
            {
                InterruptReason reason = g_interrupt_reason.load();
                if (reason != InterruptReason::NONE) {
                    g_cancel_tts_requests.store(true);
                    clear_tts_queue();
                    {
                        std::string dummy;
                        allow_xtts_file(dummy, 0);
                    }

                    done = true;
                    was_interrupted = true;
                    text_to_speak.clear();
                    tts_smart_buffer.clear();

                    if (bot_prefix_printed) {
                        if (reason == InterruptReason::VAD_SPEECH) {
                            append_status_to_current_line("int", C_STOP);
                        } else {
                            append_status_to_current_line("stop", C_STOP);
                        }
                        bot_prefix_printed = false;
                    }
                    {
                        std::lock_guard<std::mutex> lock(g_saved_generation_mutex);
                        if (reason != InterruptReason::MANUAL_STOP) {
                            const int embd_size = static_cast<int>(embd_inp.size());
                            if (embd_size == n_past) {
                                // Синхронизировано — auto-continue безопасен.
                                g_saved_n_past = n_past;
                                g_saved_embd_inp = embd_inp;
                                g_saved_timestamp = get_current_time_ms();
                                g_saved_was_interrupted = true;
                            } else {
                                // Рассинхронизация: embd_inp отстаёт от n_past
                                // (токены в embd ещё не влиты). Auto-continue
                                // отключаем, чтобы не откатиться назад в KV.
                                g_saved_was_interrupted = false;
                                if (params.verbose) {
                                    fprintf(stderr,
                                        "[Barge-in] embd_inp (%d) != n_past (%d), "
                                        "auto-continue отключён\n",
                                        embd_size, n_past);
                                }
                            }
                        } else {
                            g_saved_was_interrupted = false;
                        }
                    }

                    g_bot_state.store(BotState::IDLE);
                    break;
                }
            }

            // --- 23.16.2. Проверка: ctx_llama не null ---
            {
                std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                if (!g_ctx_llama_atomic.load()) {
                    fprintf(stderr, "\n[ERROR] ctx_llama is null during generation\n");
                    done = true; was_interrupted = true;
                    break;
                }
            }

            if (g_reset_in_progress.load()) {
                done = true; was_interrupted = true; break;
            }

            // --- 23.16.3. Проверка горячей клавиши ---
            // F1: во время генерации любая горячая клавиша (кроме Alt)
            // трактуется как стоп. Это UX-решение: пользователь ожидает,
            // что Ctrl+Space остановит генерацию. Ctrl+R/Ctrl+Right/
            // Ctrl+Delete во время генерации тоже остановят, а не сделают
            // reset/regen/delete — осознанно, потому что эти команды
            // требуют стабильного состояния. После остановки
            // close_assistant_turn (23.17) закрывает turn, если это
            // MANUAL_STOP; при VAD_SPEECH/HOTKEY_STOP — snapshot
            // сохраняется без <|eot_id|>, auto-continue восстановит как было.
            {
                std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex);
                if (!g_hotkey_pressed.empty() && g_hotkey_pressed != "Alt") {
                    g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                    g_interrupt_processed.store(true);
                    g_hotkey_pressed = "";
                }
            }

            // --- 23.16.4. Проверка лимита токенов ---
            if (new_tokens > params.n_predict) {
                if (params.verbose) {
                    fprintf(stderr, "\n[Generation] Лимит токенов (%d)\n",
                            params.n_predict);
                }
                done = true;
                break;
            }

            // ================================================================
            // 23.16.5. ОБРАБОТКА ПЕРЕПОЛНЕНИЯ КОНТЕКСТА (K-shift / iSWA)
            // ================================================================
            // Если n_past + embd.size() > n_ctx:
            //   • iSWA-модель — hard truncate до n_keep.
            //   • Обычная — удаляем 1/8 хвоста (K_SHIFT_DIVISOR), сдвигаем
            //     KV, режем embd_inp. При can_shift=false — fallback до n_keep.
            //
            // ВАЖНО: session_tokens пересобирается из embd_inp, а не только
            // усекается по длине. Иначе при удалении середины файл сессии
            // станет corrupt.
            //
            // E5: n_discard_local ограничен запасом в 1 токен, чтобы удаление
            //     середины не заехало в самый конец записи embd_inp.
            // E4: после iSWA-truncate вызываем close_assistant_turn, чтобы
            //     <|eot_id|> восстановился в KV (иначе модель продолжит
            //     за себя). close_assistant_turn не берёт лок — unique_lock
            //     уже взят.
            if (embd.size() > 0) {
                if (n_past + static_cast<int>(embd.size()) > n_ctx) {
                    std::unique_lock<std::shared_mutex> wlock(g_llama_rw_mutex);
                    llama_context* active_ctx = g_ctx_llama_atomic.load();
                    if (!active_ctx) { done = true; break; }

                    // WHY: вырожденный случай — текущий ход сам не влезает
                    // даже в полностью освобождённый контекст (огромная
                    // вставка, лимит n_keep). K-shift здесь бессилен
                    // (n_left = 0), decode чанка за n_ctx молча терял
                    // реплику, и модель отвечала, не увидев текст
                    // пользователя. Рвём ход честно.
                    if (static_cast<int>(embd.size()) > n_ctx - n_keep) {
                        fprintf(stderr,
                            "[ctx] Текущий ход (%zu ток) не помещается в "
                            "контекст (%d) даже после ротации (n_keep=%d). "
                            "Ход прерван, реплика не отправлена.",
                            embd.size(), n_ctx, n_keep);
                        done = true;
                        was_interrupted = true;
                        g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                        g_interrupt_processed.store(true);
                        close_assistant_turn(active_ctx);
                        g_bot_state.store(BotState::IDLE);
                        break;
                    }

                    llama_memory_t mem = llama_get_memory(active_ctx);

                    static const bool is_iswa_model =
                        (llama_model_n_swa(model_llama) > 0);

                    bool kv_updated = false;

                    if (is_iswa_model) {
                        if (params.verbose) {
                            fprintf(stderr,
                                "\n[iSWA] Hard truncate: n_past=%d, n_keep=%d, "
                                "ctx=%d, embd=%zu\n",
                                n_past, n_keep, n_ctx, embd.size());
                        }
                        // WHY: проверяем результат seq_rm. Для iSWA-моделей
                        // с swa_full=false (дефолт) seq_rm может вернуть true,
                        // хотя строки SWA-кэша уже перезаписаны — следующий
                        // decode даст тихо неправильный результат без ошибки
                        // в логе (issue #31457 в llama.cpp). Если вернулось
                        // false — KV восстановить нельзя, прерываем ход,
                        // чтобы не портить вывод. Для Saiga (n_swa == 0)
                        // эта ветка не выполняется.
                        bool rm_ok = llama_memory_seq_rm(mem, 0, n_keep, -1);
                        if (!rm_ok) {
                            fprintf(stderr,
                                "[iSWA] ERROR: seq_rm failed (SWA rows overwritten). "
                                "Context may be inconsistent. Aborting turn.\n");
                            done = true;
                            was_interrupted = true;
                            g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                            g_interrupt_processed.store(true);
                            // WHY: ход рвётся до 23.17, а 23.17 при
                            // was_interrupted && !MANUAL_STOP close_assistant_turn
                            // НЕ вызывает — assistant turn остался бы открытым
                            // до конца диалога (И2). Лок уже взят (unique).
                            close_assistant_turn(active_ctx);
                            g_bot_state.store(BotState::IDLE);
                            break;
                        }
                        if (embd_inp.size() > static_cast<size_t>(n_keep)) {
                            embd_inp.resize(n_keep);
                        }
                        n_past = static_cast<int>(embd_inp.size());
                        n_session_consumed = n_past;
                        session_tokens = embd_inp;

                        token_accumulator.clear();
                        last_output_buffer.clear();
                        last_output_needle.clear();
                        // WHY: при hard truncate контекст пересобирается.
                        // Буфер TTS содержит текст из «старой эпохи» —
                        // если его не очистить, он уйдёт в XTTS с
                        // разорванным контекстом.
                        tts_smart_buffer.clear();
                        embd.clear();
                        llama_sampler_reset(smpl);
                        llama_sampler_reset(smpl_high_temp);
                        if (smpl_regen) llama_sampler_reset(smpl_regen);

                        for (int& p : past_prev_arr) {
                            if (p > n_keep) p = n_keep;
                        }
                        text_heard_prev.clear();

                        // E4: восстанавливаем <|eot_id|> после truncate.
                        // close_assistant_turn не берёт лок — unique_lock
                        // уже взят.
                        close_assistant_turn(active_ctx);

                        done = true;
                        was_interrupted = false;
                        if (bot_prefix_printed) {
                            append_status_to_current_line("ctx-full", C_STATUS_STOP);
                        }
                        bot_prefix_printed = false;
                        g_bot_state.store(BotState::IDLE);
                        break;
                    }

                    const int n_left_local = std::max(0, n_past - n_keep);
                    int n_discard_local = n_left_local / K_SHIFT_DIVISOR;
                    n_discard_local = std::clamp(n_discard_local, 0,
                                                 std::max(0, n_left_local - 1));

                    // Защита от разрезания хвоста.
                    if (n_keep + n_discard_local > n_past) {
                        n_discard_local = std::max(0, n_past - n_keep - 1);
                    }

                    // E5: запас в 1 токен с конца — защита от заезда
                    // удаления в конец записи.
                    {
                        int max_discard = std::max(0,
                            static_cast<int>(embd_inp.size()) - 1 - n_keep);
                        if (n_discard_local > max_discard) {
                            n_discard_local = max_discard;
                        }
                    }

                    // WHY: окно K-shift режет по токенам, не по границам
                    // ходов. Разрез в середине старого assistant turn'а или
                    // по его <|eot_id|> приклеивал реплику пользователя к
                    // чужому незакрытому ответу — И2 нарушалась ВНУТРИ
                    // истории (деградация роли и линии повествования).
                    // Сдвигаем конец окна к первой границе хода: удаляются
                    // только ЦЕЛИКОМ закрытые ходы (eot уходит вместе с
                    // репликой, хвост начинается с чистого turn'а).
                    if (n_discard_local > 0) {
                        std::vector<llama_token> eot_tokens =
                            llama_tokenize_ex(active_ctx, preset_d.bot_suffix,
                                            /*add_bos=*/false,
                                            /*parse_special=*/true);
                        if (!eot_tokens.empty()) {
                            const int eot_len =
                                static_cast<int>(eot_tokens.size());
                            for (int p = n_keep;
                                p + eot_len <= n_keep + n_discard_local;
                                ++p) {
                                bool match = true;
                                for (int e = 0; e < eot_len; ++e) {
                                    if (embd_inp[p + e] != eot_tokens[e]) {
                                        match = false;
                                        break;
                                    }
                                }
                                if (match) {
                                    n_discard_local = (p + eot_len) - n_keep;
                                    break;
                                }
                            }
                        }
                    }
                    // WHY: скан выше урезает сброс до ПЕРВОЙ границы хода,
                    // то есть освобождает МИНИМУМ токенов (короткий старый
                    // обмен — 50–150 ток вместо целевых ~1/8 хвоста). Если
                    // освобождённого меньше дефицита, физическое место в KV
                    // после сдвига не появится: decode ниже вернёт ошибку на
                    // середине хода, откат вернёт n_past к прежнему значению,
                    // и следующая попытка повторит тот же расклад. Обнуляем
                    // сброс — управление уходит в существующий final-fallback
                    // с усечением до n_keep. Там место гарантировано: размер
                    // хода проверен в начале секции (embd <= n_ctx - n_keep),
                    // значит n_keep + embd.size() <= n_ctx.
                    if (n_discard_local > 0 &&
                        n_past + static_cast<int>(embd.size()) - n_discard_local > n_ctx) {
                        if (params.verbose) {
                            fprintf(stderr,
                                "\n[KShift] Сброс %d ток не покрывает дефицит "
                                "(n_past=%d, embd=%zu, ctx=%d) — усечение до "
                                "n_keep=%d\n",
                                n_discard_local, n_past, embd.size(), n_ctx, n_keep);
                        }
                        n_discard_local = 0;
                    }
                    if (!k_shift_enabled || !llama_memory_can_shift(mem)) {
                        if (params.verbose) {
                            fprintf(stderr, "\n[KShift] can_shift=false "
                                    "(k_shift_enabled=%d, runtime=%d), "
                                    "fallback to n_keep\n",
                                    (int)k_shift_enabled,
                                    (int)llama_memory_can_shift(mem));
                        }
                        // WHY: порядок И1 — seq_rm по ЦЕЛЕВОЙ позиции с
                        // проверкой результата, и только потом усечение
                        // embd_inp (как в iSWA-ветке выше). Прежний код
                        // резал embd_inp ДО seq_rm и игнорировал его
                        // результат: при неудаче seq_rm embd_inp остался
                        // бы усечённым при полном KV — тихая
                        // рассинхронизация (И1 нарушена молча).
                        bool rm_ok = llama_memory_seq_rm(mem, 0, n_keep, -1);
                        if (!rm_ok) {
                            fprintf(stderr,
                                "[KShift] ERROR: seq_rm failed (can_shift "
                                "fallback). Aborting turn.\n");
                            done = true;
                            was_interrupted = true;
                            g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                            g_interrupt_processed.store(true);
                            // WHY: см. iSWA-ветку — без close_assistant_turn
                            // ход остаётся незакрытым навсегда (И2).
                            close_assistant_turn(active_ctx);
                            g_bot_state.store(BotState::IDLE);
                            break;
                        }
                        embd_inp.resize(std::min(static_cast<size_t>(n_keep),
                                                embd_inp.size()));
                        n_past = static_cast<int>(embd_inp.size());
                        n_session_consumed = n_past;
                        session_tokens = embd_inp;
                        token_accumulator.clear();
                        last_output_buffer.clear();
                        last_output_needle.clear();
                        // WHY: fallback до n_keep — контекст усечён.
                        // Буфер TTS из «старой эпохи» неактуален.
                        tts_smart_buffer.clear();
                        for (int& p : past_prev_arr) {
                            if (p > n_keep) p = n_keep;
                        }
                        text_heard_prev.clear();
                        kv_updated = true;
                    }

                    if (!kv_updated && n_discard_local > 0 &&
                        n_keep + n_discard_local <= static_cast<int>(embd_inp.size()) &&
                        n_keep + n_discard_local <= n_past) {

                        bool rm_ok = llama_memory_seq_rm(mem, 0,
                                                         n_keep,
                                                         n_keep + n_discard_local);
                        if (rm_ok) {
                            llama_memory_seq_add(mem, 0,
                                                 n_keep + n_discard_local,
                                                 n_past, -n_discard_local);

                            embd_inp.erase(embd_inp.begin() + n_keep,
                                           embd_inp.begin() + n_keep + n_discard_local);

                            // Пересобираем session_tokens из embd_inp целиком:
                            // середина удалена, resize по длине даст corrupt.
                            session_tokens = embd_inp;

                            llama_sampler_reset(smpl);
                            llama_sampler_reset(smpl_high_temp);
                            if (smpl_regen) llama_sampler_reset(smpl_regen);

                            for (int& p : past_prev_arr) {
                                if (p > n_keep) {
                                    p -= n_discard_local;
                                    if (p < n_keep) p = n_keep;
                                }
                            }
                            text_heard_prev.clear();
                            // WHY: K-shift удаляет середину контекста.
                            // Буфер TTS может содержать текст, относящийся
                            // к удалённой части. Очищаем, чтобы не озвучить
                            // фрагмент с «дырявым» контекстом.
                            tts_smart_buffer.clear();
                            // WHY: синхронизация буферов хода — как в ветках
                            // iSWA/fallback выше. Окно стоп-строк и окна
                            // seqrep/loop хранят текст «до сдвига»: после
                            // удаления середины он больше не непрерывен в KV,
                            // и оставшиеся окна дают ложные срабатывания.
                            token_accumulator.clear();
                            last_output_buffer.clear();
                            last_output_needle.clear();
                            kv_updated = true;
                            if (params.verbose) {
                                fprintf(stderr, "\n[KShift] Удал. %d ток, ост: %zu "
                                        "(session_tokens=%zu)\n",
                                        n_discard_local, embd_inp.size(),
                                        session_tokens.size());
                            }
                        }
                    }

                    if (!kv_updated) {
                        if (params.verbose) {
                            fprintf(stderr, "\n[KShift] Fallback: resize to n_keep=%d\n",
                                    n_keep);
                        }
                        // WHY: тот же порядок И1, что в ветке can_shift=false.
                        bool rm_ok = llama_memory_seq_rm(mem, 0, n_keep, -1);
                        if (!rm_ok) {
                            fprintf(stderr,
                                "[KShift] ERROR: seq_rm failed (final "
                                "fallback). Aborting turn.\n");
                            done = true;
                            was_interrupted = true;
                            g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                            g_interrupt_processed.store(true);
                            // WHY: см. iSWA-ветку — без close_assistant_turn
                            // ход остаётся незакрытым навсегда (И2).
                            close_assistant_turn(active_ctx);
                            g_bot_state.store(BotState::IDLE);
                            break;
                        }
                        embd_inp.resize(std::min(static_cast<size_t>(n_keep),
                                                 embd_inp.size()));
                        // WHY: синхронизация буферов хода с усечённым
                        // контекстом — как в ветке can_shift=false выше:
                        // «хвост» старой эпохи не должен уходить в XTTS,
                        // самплеры не должны считать на устаревшем состоянии.
                        token_accumulator.clear();
                        last_output_buffer.clear();
                        last_output_needle.clear();
                        tts_smart_buffer.clear();
                        llama_sampler_reset(smpl);
                        llama_sampler_reset(smpl_high_temp);
                        if (smpl_regen) llama_sampler_reset(smpl_regen);
                        for (int& p : past_prev_arr) {
                            if (p > n_keep) p = n_keep;
                        }
                        text_heard_prev.clear();
                        session_tokens = embd_inp;
                    }

                    n_past = static_cast<int>(embd_inp.size());
                    n_session_consumed = n_past;
                    need_to_save_session = true;

                    const llama_vocab* vocab_local = llama_model_get_vocab(model_llama);
                    if (vocab_local) {
                        const llama_token bos_token = llama_vocab_bos(vocab_local);
                        if (!embd_inp.empty() && embd_inp[0] != bos_token) {
                            // WHY: BOS уже должен быть на позиции 0 (гарантия 22.22/22.24).
                            // Если его нет — не вставляем без декодирования, а логируем.
                            // Вставка без decode создаёт рассинхронизацию n_past/KV (И1).
                            if (params.verbose) {
                                fprintf(stderr, "[KShift] WARNING: embd_inp[0] != BOS, "
                                        "пропуск вставки (защита И1)\n");
                            }
                        }
                    }
                }
            }

            new_tokens++;

            // --- 23.16.6. Сохранение сессии ---
            if (embd.size() > 0 && !path_session.empty()) {
                session_tokens.insert(session_tokens.end(), embd.begin(), embd.end());
                n_session_consumed = static_cast<int>(session_tokens.size());
            }

            // ================================================================
            // 23.16.7. ДЕКОДИРОВАНИЕ
            // ================================================================
            bool decode_failed = false;
            bool decode_skipped = false;
            {
                std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                llama_context* active_ctx = g_ctx_llama_atomic.load();
                if (!active_ctx) { done = true; break; }

                if (embd.empty()) {
                    decode_skipped = true;
                } else {
                    int total_to_decode = static_cast<int>(embd.size());
                    int decoded = 0;
                    bool chunk_failed = false;
                    while (decoded < total_to_decode) {
                        int chunk = std::min(params.batch_size,
                                             total_to_decode - decoded);
                        batch.n_tokens = chunk;
                        for (int i = 0; i < chunk; ++i) {
                            batch.token[i] = embd[decoded + i];
                            batch.pos[i] = n_past + decoded + i;
                            batch.n_seq_id[i] = 1;
                            batch.seq_id[i][0] = 0;
                            batch.logits[i] = (i == chunk - 1) ? 1 : 0;
                        }
                        if (llama_decode(active_ctx, batch)) {
                            fprintf(stderr, "%s : failed to decode chunk "
                                    "(decoded=%d, chunk=%d)\n",
                                    __func__, decoded, chunk);
                            chunk_failed = true;
                            break;
                        }
                        decoded += chunk;
                    }

                    if (chunk_failed) {
                        // Раньше: decode_failed → continue. Следующая
                        // итерация шла в сэмплирование с пустым embd:
                        // после провалившегося decode логитов нет
                        // (n_outputs == 0), и llama_get_logits_ith(-1)
                        // ронял процесс — "invalid logits id -1 ..."
                        // и GGML_ASSERT в llama-sampler.cpp:941.
                        // Теперь ход рвётся честно: откат KV, закрытие
                        // assistant turn (И2), IDLE — Эмма молчит,
                        // пользователь повторяет реплику, контекст цел.
                        // Диагностика корня: если повторится, числа
                        // покажут, чем был забит контекст в момент сбоя
                        // (n_past == n_ctx → край переполнения; огромный
                        // embd → ход не влез; n_past == 0 → сборка хода).
                        fprintf(stderr,
                            "\n[ctx] decode не удался на чанке с "
                            "позиции %d (из %d ток), n_past=%d, "
                            "n_ctx=%d, n_keep=%d. Ход прерван без "
                            "ответа — повторите реплику.\n",
                            decoded, total_to_decode, n_past, n_ctx, n_keep);
                        llama_memory_seq_rm(llama_get_memory(active_ctx), 0,
                                            n_past, -1);
                        embd.clear();
                        n_past = static_cast<int>(embd_inp.size());
                        n_session_consumed = n_past;
                        if (session_tokens.size() > embd_inp.size()) {
                            session_tokens.resize(embd_inp.size());
                        }
                        was_interrupted = true;
                        g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                        g_interrupt_processed.store(true);
                        // Ход разорван до 23.17 — как в iSWA-ветке:
                        // 23.17 при was_interrupted close_assistant_turn
                        // НЕ вызывает, значит закрываем сами (И2).
                        close_assistant_turn(active_ctx);
                        g_bot_state.store(BotState::IDLE);
                        done = true;
                        break;
                    }
                }
            }

            // WHY: empty_iterations сбрасывает только УСПЕШНЫЙ decode.
            // Сразу после decode_failed embd очищен и следующая итерация
            // проходит через decode_skipped: стоявший здесь сброс обнулял
            // счётчик сразу после сбоя, и MAX_EMPTY_ITERATIONS не срабатывало.
            if (!decode_skipped) {
                empty_iterations = 0;
                embd_inp.insert(embd_inp.end(), embd.begin(), embd.end());
                n_past = static_cast<int>(embd_inp.size());
                embd.clear();

                static const bool is_iswa_model_sync =
                    (llama_model_n_swa(model_llama) > 0);
                std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                llama_context* active_ctx = g_ctx_llama_atomic.load();
                if (active_ctx) {
                    llama_pos seq_max =
                        llama_memory_seq_pos_max(llama_get_memory(active_ctx), 0);
                    if (seq_max < 0) {
                        if (n_past < n_keep) n_past = n_keep;
                        if (n_session_consumed < n_past)
                            n_session_consumed = n_past;
                    } else if (!is_iswa_model_sync) {
                        int expected_n_past = static_cast<int>(seq_max) + 1;
                        if (n_past != expected_n_past) {
                            if (params.verbose) {
                                fprintf(stderr,
                                    "\n[Sync] n_past расхождение: %d -> %d "
                                    "(seq_max=%d)\n",
                                    n_past, expected_n_past, seq_max);
                            }
                            if (expected_n_past < n_past) {
                                // KV отстаёт от n_past: откат запрещён,
                                // иначе llama_decode откажется (Y = X + 1).
                                // Прерываем ход, KV не трогаем.
                                fprintf(stderr,
                                    "[Sync] ERROR: KV отстаёт от n_past. "
                                    "Откат запрещён.\n");
                                g_interrupt_reason.store(InterruptReason::HOTKEY_STOP);
                                g_interrupt_processed.store(true);
                                n_session_consumed = static_cast<int>(embd_inp.size());
                                if (session_tokens.size() > embd_inp.size()) {
                                    session_tokens.resize(embd_inp.size());
                                }
                                done = true;
                                was_interrupted = true;
                                break;
                            }
                            if (embd_inp.size() >
                                static_cast<size_t>(expected_n_past)) {
                                embd_inp.resize(expected_n_past);
                            } else if (embd_inp.size() <
                                       static_cast<size_t>(expected_n_past)) {
                                // WHY: resize(expected_n_past) при
                                // embd_inp.size() < expected_n_past
                                // РАСШИРЯЕТ embd_inp нулями (мусорные
                                // токены). KV впереди embd_inp — это
                                // рассинхронизация. Безопаснее прервать
                                // ход, чем портить embd_inp нулями.
                                fprintf(stderr,
                                    "[Sync] ERROR: embd_inp (%zu) < "
                                    "expected_n_past (%d). Прерываю ход.\n",
                                    embd_inp.size(), expected_n_past);
                                g_interrupt_reason.store(
                                    InterruptReason::HOTKEY_STOP);
                                g_interrupt_processed.store(true);
                                done = true;
                                was_interrupted = true;
                                break;
                            }
                            n_past = expected_n_past;
                            n_session_consumed = n_past;
                        }
                    }
                }
            }

            if (done) break;

            std::string out_token_str = "";
            char out_token_symbol = 0;
            if (llama_start_generation_time == 0.0)
                llama_start_generation_time = get_current_time_ms();

            // ================================================================
            // 23.16.8. ОБРАБОТКА ВЫХОДНОГО ТОКЕНА
            // ================================================================
            {
                std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
                llama_context* active_ctx = g_ctx_llama_atomic.load();
                if (!active_ctx) { done = true; break; }

                // --- 23.16.8.1. Сохранение сессии ---
                if (!path_session.empty() && need_to_save_session) {
                    need_to_save_session = false;
                    llama_state_save_file(active_ctx, path_session.c_str(),
                        session_tokens.data(), session_tokens.size());
                }

                // --- 23.16.8.2. Выборка токена ---
                // Приоритет:
                //   1) regen_first_token — smpl_regen (temp+0.5f), один раз.
                //   2) temp != temp_next — smpl_high_temp (temp=2.0), один раз.
                //   3) иначе — стандартный smpl.
                llama_token id = 0;
                if (regen_first_token && smpl_regen != nullptr) {
                    regen_first_token = false;
                    g_regen_pending.store(false);
                    llama_sampler_reset(smpl_regen);
                    id = llama_sampler_sample(smpl_regen, active_ctx, -1);
                } else if (temp != temp_next) {
                    llama_sampler_reset(smpl_high_temp);
                    id = llama_sampler_sample(smpl_high_temp, active_ctx, -1);
                    temp = temp_next = params.temp;
                } else {
                    id = llama_sampler_sample(smpl, active_ctx, -1);
                }

                // --- 23.16.8.3. Проверка стоп-строк ---
                // G1: ANTIPROMPT_WINDOW (1024) вместо 256 — чтобы длинные
                // stop_words находились.
                {
                    std::string piece = llama_token_to_piece(active_ctx, id);
                    if (token_accumulator.size() > ANTIPROMPT_WINDOW) {
                        token_accumulator = token_accumulator.substr(
                            token_accumulator.size() - ANTIPROMPT_WINDOW);
                    }
                    token_accumulator += piece;

                    bool stop_found = false;

                    if (llama_vocab_is_eog(vocab_llama, id)) {
                        stop_found = true;
                        if (params.verbose) {
                            fprintf(stderr, "[Generation] EOG токен %d '%s'\n",
                                    id, piece.c_str());
                        }
                    }

                    if (!stop_found && llama_vocab_is_control(vocab_llama, id)) {
                        stop_found = true;
                        if (params.verbose) {
                            fprintf(stderr, "[Generation] Control токен %d '%s'\n",
                                    id, piece.c_str());
                        }
                    }

                    if (!stop_found && piece.find("<|eo_id|>") != std::string::npos) {
                        stop_found = true;
                        if (params.verbose) {
                            fprintf(stderr, "[Generation] Неправильный EOG: '%s'\n",
                                    piece.c_str());
                        }
                    }

                    if (!stop_found) {
                        for (const auto& s : preset_d.stop_strings) {
                            size_t pos = token_accumulator.find(s);
                            if (pos != std::string::npos) {
                                token_accumulator = token_accumulator.substr(0, pos);
                                stop_found = true;
                                if (params.verbose) {
                                    fprintf(stderr, "[Generation] Stop string '%s'\n",
                                            s.c_str());
                                }
                                break;
                            }
                        }
                    }

                    if (stop_found) {
                        done = true;
                        break;
                    }
                }

                // --- 23.16.8.4. Обработка выходного токена ---
                if (id != llama_vocab_eos(vocab_llama)) {
                    embd.push_back(id);
                    out_token_str = llama_token_to_piece(active_ctx, id);

                    // WHY: проверяем stop-words по СЫРОМУ piece ДО фильтрации
                    // <0xNN>. Иначе байтовые токены (эмодзи, редкие символы),
                    // заданные в --stop-words, удаляются фильтром ниже и
                    // никогда не попадают в буфер проверки антипромптов.
                    // Сравнение — точное совпадение piece с stop-word,
                    // чтобы не ловить ложные срабатывания на подстроках.
                    if (!out_token_str.empty()) {
                        for (const auto& s : preset_d.stop_strings) {
                            if (out_token_str == s) {
                                if (params.verbose) {
                                    fprintf(stderr, "[Generation] Stop word (raw piece): '%s'\n",
                                            out_token_str.c_str());
                                }
                                done = true;
                                break;
                            }
                        }
                        if (done) break;
                    }

                    // Фильтрация "битых" токенов которые могут появляться
                    // как артефакты токенизатора (например, <0xF0>, <0x9F>).
                    // Это может происходить когда модель генерирует токены
                    // которые являются частями многобайтных символов (эмодзи).
                    // Такие токены не должны попадать в вывод.
                    if (out_token_str.size() >= 4 &&
                        out_token_str[0] == '<' &&
                        out_token_str[1] == '0' &&
                        out_token_str[2] == 'x' &&
                        out_token_str.back() == '>') {
                        // Это "битый" токен вида <0xF0>. Пропускаем его.
                        if (params.verbose) {
                            fprintf(stderr, "[Token] Пропущен битый токен: '%s'\n",
                                    out_token_str.c_str());
                        }
                        out_token_str = "";
                    }
                    // WHY: байтовые токены приходят по одному байту.
                    // Накапливаем и извлекаем только полные символы.
                    // Если полный символ ещё не собран — out_token_str
                    // станет пустым, и этот токен "молча" накопится.
                    pending_utf8_bytes += out_token_str;
                    out_token_str = extract_complete_utf8(pending_utf8_bytes);

                    // Вырезаем плейсхолдеры {0}..{5}, если модель их сгенерировала.
                    for (const char * ph : {"{0}", "{1}", "{2}", "{3}", "{4}", "{5}"}) {
                        size_t p = out_token_str.find(ph);
                        if (p != std::string::npos) {
                            out_token_str.erase(p, std::strlen(ph));
                        }
                    }

                    // --- 23.16.8.5. Видимый токен ---
                    // Голос один на всё приложение (XTTS). Персонаж один:
                    // «Имя:» в ответе ничего не переключает — реплики за
                    // пользователя останавливают антипромпты (22.30 /
                    // 23.16.8.7), а дубль имени бота в начале ответа режет
                    // дедупликация префикса (23.16.8.6).
                    std::string visible_token = out_token_str;

                    // --- 23.16.8.6. Консоль ---
                    // WHY: Фильтрация reasoning-тегов и ИМЕНИ БОТА из консольного вывода.
                    //      Даже если --stop-words сработал, модель могла успеть
                    //      выдать закрывающий тег или свое имя в буфер.
                    // Дубль "Эмма: " в начале ответа режем: база сравнения —
                    // antiprompt_accumulator (23.16.8.7), окно — первые токены.
                    if (tokens_in_reply < 4 && !visible_token.empty()) {
                        std::string check_buf =
                            antiprompt_accumulator + visible_token;
                        
                        // Варианты префиксов, которые нужно вырезать
                        std::vector<std::string> bad_prefixes = {
                            current_bot_name + chat_symb,  // "Эмма: "
                            current_bot_name + ":",        // "Эмма:"
                            LowerCase(current_bot_name) + chat_symb,
                            LowerCase(current_bot_name) + ":"
                        };
                        
                        for (const auto& prefix : bad_prefixes) {
                            if (check_buf.size() >= prefix.size() &&
                                check_buf.compare(0, prefix.size(), prefix) == 0) {
                                // Префикс найден в начале check_buf
                                // Проверяем границу: после префикса должен идти пробел/перевод/конец/UTF-8
                                bool valid_boundary = false;
                                if (check_buf.size() == prefix.size()) {
                                    valid_boundary = true;
                                } else {
                                    unsigned char next_c = static_cast<unsigned char>(check_buf[prefix.size()]);
                                    valid_boundary = (next_c == ' ' || next_c == '\t' || 
                                                    next_c == '\n' || next_c == '\r' ||
                                                    next_c >= 0x80);
                                }
                                
                                if (valid_boundary) {
                                       // Вычисляем, сколько байт префикса уже
                                    // накоплено (antiprompt_accumulator
                                    // зеркалит видимый поток).
                                    size_t prefix_in_text = std::min(
                                        antiprompt_accumulator.size(),
                                        prefix.size());

                                    // Последняя валидная граница UTF-8
                                    // в накопителе.
                                    size_t utf8_boundary = 0;
                                    while (utf8_boundary < prefix_in_text) {
                                        unsigned char c = static_cast<unsigned char>(
                                            antiprompt_accumulator[utf8_boundary]);
                                        size_t char_len = 1;
                                        if ((c & 0xE0) == 0xC0) char_len = 2;
                                        else if ((c & 0xF0) == 0xE0) char_len = 3;
                                        else if ((c & 0xF8) == 0xF0) char_len = 4;
                                        if (utf8_boundary + char_len > prefix_in_text) break;
                                        utf8_boundary += char_len;
                                    }
                                    prefix_in_text = utf8_boundary;

                                    // Накопитель должен начинаться с части префикса
                                    if (prefix_in_text == 0 ||
                                        antiprompt_accumulator.compare(
                                            0, prefix_in_text, prefix,
                                            0, prefix_in_text) == 0) {
                                        // Вырезаем префикс из накопителя —
                                        // чтобы 23.16.8.7 не принял его за
                                        // антипромпт и не остановил ответ.
                                        if (prefix_in_text > 0) {
                                            antiprompt_accumulator =
                                                antiprompt_accumulator.substr(
                                                    prefix_in_text);
                                        }
                                        
                                        // Вычисляем, сколько байт нужно убрать из visible_token
                                        size_t to_remove_from_visible = prefix.size() - prefix_in_text;
                                        
                                        // Находим первую валидную границу UTF-8 в visible_token
                                        size_t utf8_boundary_vis = to_remove_from_visible;
                                        while (utf8_boundary_vis < visible_token.size()) {
                                            unsigned char c = static_cast<unsigned char>(visible_token[utf8_boundary_vis]);
                                            if ((c & 0xC0) != 0x80) break; // Валидный лид-байт
                                            utf8_boundary_vis++;
                                        }
                                        to_remove_from_visible = utf8_boundary_vis;
                                        
                                        if (visible_token.size() <= to_remove_from_visible) {
                                            // Весь visible_token — часть префикса
                                            visible_token = "";
                                        } else {
                                            // Убираем только часть префикса из visible_token
                                            visible_token = visible_token.substr(to_remove_from_visible);
                                        }
                                        
                                        if (g_verbose_mode.load()) {
                                            fprintf(stderr, "[BotPrefix] Удалён дубль '%s' "
                                                    "(accum=%zu, visible=%zu)\n",
                                                    prefix.c_str(),
                                                    antiprompt_accumulator.size(),
                                                    visible_token.size());
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    // >>> КОНЕЦ ПАТЧА <<<

                    {
                        think_tag_buffer += visible_token;
                        // WHY: ограничиваем буфер 4096 байтами, чтобы не рос
                        // бесконечно при длинных think-блоках. 256 было мало:
                        // закрывающий тег мог не поместиться в окно.
                        if (think_tag_buffer.size() > 4096) {
                            // WHY: окно ужималось до 256 байт вопреки
                            // собственному комментарию; «</think>», разрезанный
                            // границей обрезки, не находился никогда, и весь
                            // остаток хода считался think-блоком.
                            think_tag_buffer = think_tag_buffer.substr(
                                think_tag_buffer.size() - 4096);
                        }
                        // Проверяем открывающий тег — в накопленном буфере,
                        // а не в одном токене. Обрабатываем только если ещё
                        // НЕ внутри блока (иначе повторно сработает на "</think>").
                        if (!in_think_block) {
                            if (think_tag_buffer.find("<think>") != std::string::npos ||
                                think_tag_buffer.find("<|channel|>thought") != std::string::npos) {
                                in_think_block = true;
                                visible_token = ""; // Очищаем сам токен-триггер
                                // Текст ДО <think> уже выведен в предыдущих
                                // итерациях. Очищаем буфер, чтобы не искать
                                // закрывающий тег в уже выведенном тексте.
                                think_tag_buffer.clear();
                            }
                        }
                        // Если мы внутри блока размышлений, ищем закрывающий
                        // тег В НАКОПЛЕННОМ БУФЕРЕ, а не в текущем токене.
                        // WHY: тег </think> может прийти разбитым на два
                        // токена ("</th" + "ink>"). Поиск в visible_token
                        // его не найдёт; поиск в think_tag_buffer — найдёт.
                        if (in_think_block) {
                            size_t close_pos = think_tag_buffer.find("</think>");
                            size_t close_len = 8;
                            if (close_pos == std::string::npos) {
                                close_pos = think_tag_buffer.find("<|/channel|>");
                                close_len = 14;
                            }
                            if (close_pos == std::string::npos) {
                                close_pos = think_tag_buffer.find("<|channel|>final");
                                close_len = 16;
                            }
                            if (close_pos != std::string::npos) {
                                in_think_block = false;
                                // Извлекаем текст ПОСЛЕ закрывающего тега —
                                // это начало видимого ответа.
                                visible_token = think_tag_buffer.substr(close_pos + close_len);
                                think_tag_buffer.clear();
                            } else {
                                visible_token = ""; // Скрываем содержимое блока
                            }
                        }
                    }
                    // WHY: складываем видимый поток в буфер и выпускаем
                    // только ту часть, которая НЕ может оказаться началом
                    // служебного маркера. Огрызок "<|eot_id|" больше не
                    // попадает ни в консоль, ни в text_to_speak, ни в
                    // antiprompt_accumulator — он ждёт продолжения.
                    pending_visible_tail += visible_token;
                    {
                        // WHY: 23.16.8.7 сравнивает СУФФИКС выпущенного потока.
                        // Если хвост уже заканчивается ПОЛНЫМ антипромптом,
                        // придерживать его нельзя: пока он в буфере, суффикс не
                        // совпадает, а после прихода '\n' не совпадёт вовсе —
                        // «голый» антипромпт "Имя:" перестанет срабатывать и
                        // модель допишет реплику за пользователя. Полный маркер
                        // выпускаем сразу (KV-откат и обрезка TTS отработают в
                        // 23.16.8.7), неполный префикс — держим.
                        bool full_marker = false;
                        for (const std::string& m : antiprompts) {
                            if (m.empty() || m.size() > pending_visible_tail.size()) continue;
                            if (pending_visible_tail.compare(
                                    pending_visible_tail.size() - m.size(), m.size(), m) == 0) {
                                full_marker = true;
                                break;
                            }
                        }
                        size_t hold = full_marker
                            ? 0
                            : partial_marker_tail_len(pending_visible_tail);
                        size_t emit_len = pending_visible_tail.size() - hold;
                        visible_token = pending_visible_tail.substr(0, emit_len);
                        pending_visible_tail.erase(0, emit_len);
                    }
                    if (!visible_token.empty()) {
                        std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
                        if (!bot_prefix_printed) {
                            print_bot_prefix(current_bot_name);
                            bot_prefix_printed = true;
                        }
                        printf("%s", visible_token.c_str());
                        fflush(stdout);
                        tokens_in_reply++;
                    }
                    text_to_speak += visible_token;
                    full_response_text += visible_token;
                    antiprompt_accumulator += visible_token;
                    if (antiprompt_accumulator.size() > ANTIPROMPT_WINDOW) {
                        antiprompt_accumulator =
                            antiprompt_accumulator.substr(
                                antiprompt_accumulator.size() - ANTIPROMPT_WINDOW);
                    }

                    // --- 23.16.8.7. Проверка антипромптов ---
                    // G1: ANTIPROMPT_WINDOW (1024) вместо 256.
                    // WHY (патч 2): если антипромпт сработал (например,
                    // "Адам: " из 22.30), токены антипромпта УЖЕ декодированы
                    // в KV и УЖЕ лежат в embd_inp. Без отката следующий ход
                    // видит "Адам: " в KV и продолжает с него — симптом
                    // "Адам, Адам". Откатываем embd_inp, n_past, session_tokens
                    // и KV до позиции ДО антипромпта, чтобы модель не видела
                    // его в контексте.
                    {
                        bool antiprompt_hit = false;
                        std::string antiprompt_matched = "";
                        // Окно проверки — ПОЛНЫЙ видимый текст хода. К этому
                        // месту text_to_speak содержит ТОЛЬКО текущий токен:
                        // 23.16.8.8 в конце КАЖДОЙ итерации переливает его в
                        // tts_smart_buffer и очищает. Мульти-токенные
                        // антипромпты («Адам: », «Эмма: », стоп-слова) в окне
                        // из одного токена не ловились никогда, и откат KV
                        // (ПАТЧ 2 ниже) не срабатывал.
                        std::string last_output_buffer_ap = antiprompt_accumulator;
                        if (last_output_buffer_ap.size() > ANTIPROMPT_WINDOW) {
                            last_output_buffer_ap = last_output_buffer_ap.substr(
                                last_output_buffer_ap.size() - ANTIPROMPT_WINDOW);
                        }
                        for (const std::string& antiprompt : antiprompts) {
                            if (last_output_buffer_ap.length() >= antiprompt.length()) {
                                std::string end_part = last_output_buffer_ap.substr(
                                    last_output_buffer_ap.length() - antiprompt.length());
                                if (end_part == antiprompt) {
                                    antiprompt_hit = true;
                                    antiprompt_matched = antiprompt;
                                    break;
                                }
                            }
                        }
                         if (antiprompt_hit) {
                            // Именные антипромпты режем сразу, без
                            // min_tokens-эскалации: эскалация на начале
                            // реплики обычно выдаёт ещё один дубль имени.
                            // WHY: голые имена ("Адам:") тоже именные
                            // антипромпты — режем сразу, без
                            // min_tokens-эскалации, иначе 8 токенов
                            // (--min-tokens 8) модель успевала
                            // дописать за пользователя.
                            bool is_name_antiprompt =
                                (antiprompt_matched == params.person + chat_symb) ||
                                (antiprompt_matched == params.person + ":") ||
                                (antiprompt_matched == current_bot_name + chat_symb) ||
                                (antiprompt_matched == current_bot_name + ":");
                            if (params.min_tokens > 0 &&
                                tokens_in_reply < params.min_tokens &&
                                !is_name_antiprompt) {
                                // WHY: при эскалации совпадение раньше НЕ
                                // резалось из tts_smart_buffer/text_to_speak:
                                // служебный маркер уходил в XTTS и консоль, а
                                // на следующем токене суффикс уже не совпадал
                                // (проверка строго по хвосту) — второго
                                // шанса отрезать не было никогда.
                                std::string combined_esc =
                                    tts_smart_buffer + text_to_speak;
                                size_t esc_pos =
                                    combined_esc.rfind(antiprompt_matched);
                                if (esc_pos != std::string::npos) {
                                    combined_esc =
                                        combined_esc.substr(0, esc_pos);
                                    trim_spaces_only(combined_esc);
                                    tts_smart_buffer = combined_esc;
                                    text_to_speak.clear();
                                }
                                temp_next = params.temp + 0.3f;
                            } else {
                                // Антипромпт лежит ЧАСТЬЮ в tts_smart_buffer
                                // (ранее накопленные токены) и ЧАСТЬЮ в
                                // text_to_speak (текущий токен). Режем по
                                // ПОСЛЕДНЕМУ вхождению в объединении — ровно
                                // там, где сработала проверка хвоста.
                                std::string combined =
                                    tts_smart_buffer + text_to_speak;
                                size_t pos_in_speak =
                                    combined.rfind(antiprompt_matched);
                                if (pos_in_speak != std::string::npos) {
                                    combined = combined.substr(0, pos_in_speak);
                                    trim_spaces_only(combined);
                                    tts_smart_buffer = combined;
                                    text_to_speak.clear();
                                }
                                // --- ПАТЧ 2: откат KV и embd_inp ---
                                // Токенизируем антипромпт тем же способом,
                                // каким он попал в embd_inp (parse_special=false,
                                // add_bos=false). Получаем ровно те токены,
                                // которые надо удалить с конца embd_inp.
                                // WHY: отдельный shared_lock НЕ берём — блок
                                // 23.16.8 уже держит rlock с 23.16.8.x. Повторный
                                // lock_shared на том же std::shared_mutex из того
                                // же потока — UB по стандарту (на MSVC случайно
                                // работает через SRWLOCK, но полагаться нельзя).
                                llama_context* active_ap = g_ctx_llama_atomic.load();
                                if (active_ap) {
                                    std::vector<llama_token> ap_tokens =
                                        llama_tokenize_ex(active_ap,
                                            antiprompt_matched,
                                            /*add_bos=*/false,
                                            /*parse_special=*/false);
                                    int rollback = static_cast<int>(ap_tokens.size());
                                    if (params.verbose) {
                                        fprintf(stderr,
                                            "[Antiprompt] matched='%s', tokens=%d, "
                                            "embd_inp=%zu, n_past=%d\n",
                                            antiprompt_matched.c_str(), rollback,
                                            embd_inp.size(), n_past);
                                    }
                                    // Защита: откатываем только если токены
                                    // антипромпта влезают в embd_inp ПЛЮС ещё
                                    // не декодированный хвост embd.
                                    // WHY: токен, завершивший антипромпт,
                                    // кладётся в embd (23.16.8.4) и попадает в
                                    // embd_inp только на СЛЕДУЮЩЕЙ итерации
                                    // (23.16.7). Сверка хвоста embd_inp с
                                    // ПОЛНОЙ ретокенизацией ap_tokens была
                                    // смещена ровно на этот токен:
                                    // suffix_matches = false почти всегда,
                                    // откат пропускался и «Адам:» оставался
                                    // в KV (симптом «Адам, Адам»).
                                    const int pending_ap =
                                        static_cast<int>(embd.size());
                                    const int rollback_rest =
                                        rollback - pending_ap;
                                    if (rollback > 0 &&
                                        rollback_rest >= 0 &&
                                        rollback_rest <= static_cast<int>(embd_inp.size())) {
                                        // Проверяем, что хвост embd_inp
                                        // (rollback_rest токенов) + ожидающий
                                        // embd (pending_ap токенов) совпадают
                                        // с ap_tokens. Если нет — антипромпт
                                        // был собран из других токенов, откат
                                        // не нужен (лучше оставить как было,
                                        // чем сломать KV).
                                        bool suffix_matches = true;
                                        if (rollback_rest > 0) {
                                            size_t off = embd_inp.size() -
                                                         static_cast<size_t>(rollback_rest);
                                            for (int k = 0; k < rollback_rest; ++k) {
                                                if (embd_inp[off + k] != ap_tokens[k]) {
                                                    suffix_matches = false;
                                                    break;
                                                }
                                            }
                                        }
                                        for (int k = 0;
                                             suffix_matches && k < pending_ap; ++k) {
                                            if (embd[static_cast<size_t>(k)] !=
                                                ap_tokens[rollback_rest + k]) {
                                                suffix_matches = false;
                                                break;
                                            }
                                        }
                                        if (suffix_matches) {
                                            // WHY: сначала пробуем seq_rm с целевой
                                            // позицией, и только при успехе меняем
                                            // embd_inp. Иначе при неудаче seq_rm
                                            // embd_inp уже усечён, а KV — нет (И1).
                                            // pending-токены в KV НЕ декодированы,
                                            // поэтому seq_rm идёт до
                                            // embd_inp.size() - rollback_rest.
                                            int new_n_past =
                                                static_cast<int>(embd_inp.size()) - rollback_rest;
                                            bool rm_ok = llama_memory_seq_rm(
                                                llama_get_memory(active_ap), 0,
                                                new_n_past, -1);
                                            if (rm_ok) {
                                                if (rollback_rest > 0) {
                                                    embd_inp.erase(
                                                        embd_inp.end() - rollback_rest,
                                                        embd_inp.end());
                                                }
                                                // WHY: недекодированный хвост
                                                // антипромпта из embd — дроп:
                                                // в KV его нет, в embd_inp его
                                                // больше не будет.
                                                embd.clear();
                                                n_past = new_n_past;
                                                n_session_consumed = n_past;
                                                if (session_tokens.size() > embd_inp.size()) {
                                                    session_tokens.resize(embd_inp.size());
                                                }
                                                if (params.verbose) {
                                                    fprintf(stderr,
                                                        "[Antiprompt] rollback OK: "
                                                        "embd_inp=%zu, n_past=%d\n",
                                                        embd_inp.size(), n_past);
                                                }
                                            } else {
                                                // seq_rm не удался — не трогаем
                                                // embd_inp, прерываем ход.
                                                if (params.verbose) {
                                                    fprintf(stderr,
                                                        "[Antiprompt] seq_rm failed, "
                                                        "turn aborted\n");
                                                }
                                            }
                                        } else {
                                            if (params.verbose) {
                                                fprintf(stderr,
                                                    "[Antiprompt] suffix mismatch, "
                                                    "rollback skipped\n");
                                            }
                                        }
                                    } else {
                                        if (params.verbose) {
                                            fprintf(stderr,
                                                "[Antiprompt] rollback=%d out of "
                                                "range (embd_inp=%zu), skipped\n",
                                                rollback, embd_inp.size());
                                        }
                                    }
                                }
                                // --- конец ПАТЧ 2 ---
                                done = true;
                                break;
                            }
                        }
                    }

                    // --- 23.16.8.8. Отправка в TTS по предложениям ---
                    // ВАЖНО: tts_smart_buffer очищается только при успешной
                    // отправке. Если скобки не закрыты — текст остаётся
                    // в буфере и уйдёт следующим чанком или в финале.
                    // C6: strip_dialog_prefixes здесь больше не вызывается —
                    //     он в send_tts_single_chunk (17.3), после
                    //     clean_text_for_tts.
                    tts_smart_buffer += text_to_speak;
                    text_to_speak.clear();

                    auto enqueue_tts_chunk = [&](std::string to_send) {
                        // WHY: чистились только stop_sequence и bot_suffix;
                        // user_suffix и слова --stop-words (все входят в
                        // stop_strings) доезжали до XTTS, если стоп-строка
                        // обрезала ход в 23.16.8.3 частично.
                        for (const auto& s : preset_d.stop_strings) {
                            if (!s.empty()) {
                                to_send = string_replace_all(to_send, s, "");
                            }
                        }

                        bool was_space_terminated = false;
                        if (!to_send.empty()) {
                            char lastc = to_send.back();
                            was_space_terminated = (lastc == ' ' || lastc == '\t' ||
                                                    lastc == '\n' || lastc == '\r');
                        }
                        trim_spaces_only(to_send);
                        if (!to_send.empty() && !was_space_terminated) {
                            char lastc = to_send.back();
                            if (lastc != '.' && lastc != '!' &&
                                lastc != '?' && lastc != ':' &&
                                lastc != ';' && lastc != ',') {
                                to_send += ' ';
                            }
                        }

                        int open_p = 0, open_b = 0, open_c = 0;
                        for (char c : to_send) {
                            if (c == '(') open_p++; else if (c == ')') open_p--;
                            else if (c == '[') open_b++; else if (c == ']') open_b--;
                            else if (c == '{') open_c++; else if (c == '}') open_c--;
                        }
                        if (open_p > 0 || open_b > 0 || open_c > 0) {
                            // Не отправляем — незакрытые скобки. Текст
                            // остаётся в буфере вызывающего.
                            return false;
                        }

                        if (!to_send.empty() &&
                            g_interrupt_reason.load() == InterruptReason::NONE) {
                            wait_for_tts_idle();
                            // wait_for_tts_idle спит до sleep_before_xtts мс;
                            // за это время мог прийти barge-in. Без повторной
                            // проверки чанк ставился в очередь УЖЕ ПОСЛЕ
                            // начала прерывания — а на последнем токене хода
                            // он вообще миновал 23.16.1 (закрывается в 23.17).
                            if (g_interrupt_reason.load() == InterruptReason::NONE) {
                                enqueue_tts(make_tts_req(to_send));
                                update_console_title(current_bot_name, "Speaking...");
                            }
                        }
                        return true;
                    };

                    bool should_send = false;
                    size_t buf_len = tts_smart_buffer.size();
                    if (buf_len >= 1) {
                        char last_char = tts_smart_buffer[buf_len - 1];
                        bool punctuation_ok = false;
                        if (last_char == '!' || last_char == '?') {
                            punctuation_ok = true;
                        }
                        else if (last_char == '.' || last_char == '\n') {
                            if (last_char == '\n') {
                                punctuation_ok = true;
                            } else if (buf_len >= 2) {
                                char prev = tts_smart_buffer[buf_len - 2];
                                if (!std::isdigit(static_cast<unsigned char>(prev))) {
                                    punctuation_ok = true;
                                }
                            } else {
                                punctuation_ok = true;
                            }
                        }
                        if (punctuation_ok) should_send = true;

                        if (last_char == ':' && buf_len >= 2) {
                            char prev = tts_smart_buffer[buf_len - 2];
                            if (std::isspace(static_cast<unsigned char>(prev)) ||
                                buf_len <= 2) {
                                should_send = true;
                            }
                        }
                    }
                    if (!should_send && buf_len >= 2) {
                        char c1 = tts_smart_buffer[buf_len - 2];
                        char c2 = tts_smart_buffer[buf_len - 1];
                        if ((c1 == '.' || c1 == '!' || c1 == '?') &&
                            std::isspace(static_cast<unsigned char>(c2))) {
                            bool prev_is_digit = false;
                            if (buf_len >= 3) {
                                prev_is_digit = std::isdigit(
                                    static_cast<unsigned char>(
                                        tts_smart_buffer[buf_len - 3]));
                            }
                            if (!(c1 == '.' && prev_is_digit)) {
                                should_send = true;
                            }
                        }
                    }

                    if (!should_send && params.split_after > 0 &&
                        static_cast<int>(tts_smart_buffer.size()) >= params.split_after &&
                        g_interrupt_reason.load() == InterruptReason::NONE) {
                        int split_open_p = 0, split_open_b = 0, split_open_c = 0;
                        for (char c : tts_smart_buffer) {
                            if (c == '(') split_open_p++;
                            else if (c == ')') split_open_p = std::max(0, split_open_p - 1);
                            else if (c == '[') split_open_b++;
                            else if (c == ']') split_open_b = std::max(0, split_open_b - 1);
                            else if (c == '{') split_open_c++;
                            else if (c == '}') split_open_c = std::max(0, split_open_c - 1);
                        }
                        if (split_open_p == 0 && split_open_b == 0 && split_open_c == 0) {
                            should_send = true;
                        }
                    }

                    if (!should_send && buf_len > 300 &&
                        g_interrupt_reason.load() == InterruptReason::NONE) {
                        size_t search_end = (buf_len > 100) ? (buf_len - 100) : 0;
                        size_t cut_pos = std::string::npos;
                        int e_open_p = 0, e_open_b = 0, e_open_c = 0;
                        for (size_t ei = 0; ei < search_end; ++ei) {
                            char ec = tts_smart_buffer[ei];
                            if      (ec == '(') e_open_p++;
                            else if (ec == ')') e_open_p = std::max(0, e_open_p - 1);
                            else if (ec == '[') e_open_b++;
                            else if (ec == ']') e_open_b = std::max(0, e_open_b - 1);
                            else if (ec == '{') e_open_c++;
                            else if (ec == '}') e_open_c = std::max(0, e_open_c - 1);
                            else if ((ec == '.' || ec == '!' || ec == '?') &&
                                     e_open_p == 0 && e_open_b == 0 && e_open_c == 0) {
                                cut_pos = ei;
                            }
                        }

                        if (cut_pos != std::string::npos && cut_pos > 150) {
                            std::string to_send_part =
                                tts_smart_buffer.substr(0, cut_pos + 1);
                            if (enqueue_tts_chunk(to_send_part)) {
                                tts_smart_buffer = tts_smart_buffer.substr(cut_pos + 1);
                                
                                // WHY: Синхронизируем буферы seqrep с остатком текста.
                                // Если мы отправили часть текста в TTS, то для детектора повторов
                                // эта часть "исчезла" из текущего контекста генерации.
                                // Мы не можем точно знать, сколько токенов ушло, поэтому
                                // безопасно обнулить needle, чтобы не ловить ложные повторы
                                // на стыке чанков.
                                last_output_needle.clear();
                            }
                            // F2: при разрезе длинного буфера seqrep/loop detection не применяются 
                            // к разрезанному токену — токен уходит в TTS, защита от повторов
                            // проверяется на следующей итерации. Осознанный компромисс: разрез 
                            // длинного буфера важнее проверки одного токена.
                            continue;
                        }
                    }
                    if (should_send && !tts_smart_buffer.empty() &&
                        g_interrupt_reason.load() == InterruptReason::NONE) {
                        std::string to_send = tts_smart_buffer;
                        if (enqueue_tts_chunk(to_send)) {
                            tts_smart_buffer.clear();
                        }
                    }

                    // --- 23.16.8.9. Seqrep — защита от повторов ---
                    if (params.seqrep && !out_token_str.empty()) {
                        if (utf8_length(last_output_needle) > 25) {
                            last_output_needle = utf8_substr(last_output_needle, 5,
                                utf8_length(last_output_needle) - 5);
                        }
                        last_output_needle += out_token_str;
                        out_token_symbol = out_token_str[out_token_str.size() - 1];
                        if (out_token_symbol == ' ' || out_token_symbol == '.' ||
                            out_token_symbol == ',' || out_token_symbol == '!' ||
                            out_token_symbol == '?') {
                            if (utf8_length(last_output_buffer) > 300 &&
                                utf8_length(last_output_needle) >= 8 &&
                                last_output_buffer.find(last_output_needle)
                                    != std::string::npos) {
                                if (params.verbose)
                                    fprintf(stderr, "[Seqrep] Повтор '%s'\n",
                                            last_output_needle.c_str());
                                seqrep_counter++;
                                if (seqrep_counter >= 3) {
                                    if (params.verbose)
                                        fprintf(stderr,
                                            "[Seqrep] Стоп после %d\n",
                                            seqrep_counter);
                                    done = true;
                                    break;
                                }
                                int symbols_to_delete = utf8_length(last_output_needle);
                                std::vector<llama_token> tokens_to_del =
                                    llama_tokenize_ex(active_ctx,
                                        last_output_needle, false, false);
                                int rollback_num = static_cast<int>(tokens_to_del.size());
                                // WHY (зеркало отката в антипромптах, 23.16.8.7):
                                // сверяем ретокенизацию needle с фактическим хвостом
                                // embd_inp. Повтор мог быть собран из других токенов,
                                // тогда откат разъедет embd_inp и KV (И1). Не совпало
                                // — откат пропускаем, остаётся temp-подстройка.
                                // WHY (зеркало антипромптов): needle
                                // включает текст ТЕКУЩЕГО токена, который
                                // лежит в embd, а не в embd_inp. Сверка
                                // хвоста embd_inp с полной ретокенизацией
                                // была смещена на 1 токен — откат
                                // пропускался, temp не поднимался.
                                const int pending_sq =
                                    static_cast<int>(embd.size());
                                const int rollback_rest =
                                    rollback_num - pending_sq;
                                bool suffix_matches =
                                    rollback_num > 0 &&
                                    rollback_rest >= 0 &&
                                    rollback_rest <= static_cast<int>(embd_inp.size());
                                if (suffix_matches) {
                                    if (rollback_rest > 0) {
                                        size_t off = embd_inp.size() -
                                                     static_cast<size_t>(rollback_rest);
                                        for (int k = 0; k < rollback_rest; ++k) {
                                            if (embd_inp[off + k] != tokens_to_del[k]) {
                                                suffix_matches = false;
                                                break;
                                            }
                                        }
                                    }
                                    for (int k = 0;
                                         suffix_matches && k < pending_sq; ++k) {
                                        if (embd[static_cast<size_t>(k)] !=
                                            tokens_to_del[rollback_rest + k]) {
                                            suffix_matches = false;
                                            break;
                                        }
                                    }
                                }
                                if (suffix_matches) {
                                    // Сначала seq_rm, потом усечение
                                    // embd_inp. Если seq_rm не удался — не
                                    // трогаем ни KV, ни embd_inp (И1).
                                    int new_n_past =
                                        static_cast<int>(embd_inp.size()) -
                                        rollback_rest;
                                    bool rm_ok = llama_memory_seq_rm(
                                        llama_get_memory(active_ctx), 0,
                                        new_n_past, -1);
                                    if (rm_ok) {
                                        if (rollback_rest > 0) {
                                            embd_inp.erase(
                                                embd_inp.end() - rollback_rest,
                                                embd_inp.end());
                                        }
                                        embd.clear();
                                        n_past = new_n_past;
                                        n_session_consumed = n_past;
                                        if (session_tokens.size() >
                                            embd_inp.size()) {
                                            session_tokens.resize(embd_inp.size());
                                        }
                                        // WHY: логиты в контексте посчитаны для
                                        // позиции ПОСЛЕ удалённого хвоста. Идти в
                                        // сэмплер нельзя: следующая итерация увидит
                                        // пустой embd (decode_skipped) и выберет
                                        // токен по распределению, которого в KV
                                        // уже нет. Снимаем клетку последнего
                                        // оставшегося токена и кладём его в embd —
                                        // следующий decode вернёт его на ту же
                                        // позицию и пересчитает логиты (И1 цел).
                                        if (n_past > 0 && !embd_inp.empty()) {
                                            llama_memory_seq_rm(
                                                llama_get_memory(active_ctx), 0,
                                                n_past - 1, -1);
                                            embd.push_back(embd_inp.back());
                                            embd_inp.pop_back();
                                            n_past = static_cast<int>(embd_inp.size());
                                            n_session_consumed = n_past;
                                            if (session_tokens.size() > embd_inp.size()) {
                                                session_tokens.resize(embd_inp.size());
                                            }
                                        }
                                        // text_to_speak здесь УЖЕ ПУСТ
                                        // (перелит в tts_smart_buffer в
                                        // 23.16.8.8). Чистим хвост повтора
                                        // из tts_smart_buffer, иначе
                                        // задвоенный текст уйдёт в XTTS.
                                        std::string combined =
                                            tts_smart_buffer + text_to_speak;
                                        int have = utf8_length(combined);
                                        if (symbols_to_delete <= have) {
                                            combined = utf8_substr(combined, 0,
                                                have - symbols_to_delete);
                                        } else {
                                            combined.clear();
                                        }
                                        trim_spaces_only(combined);
                                        tts_smart_buffer = combined;
                                        text_to_speak.clear();
                                        last_output_needle = utf8_substr(
                                            last_output_needle, 0,
                                            utf8_length(last_output_needle) -
                                                symbols_to_delete);
                                        last_output_buffer = utf8_substr(
                                            last_output_buffer, 0,
                                            utf8_length(last_output_buffer) -
                                                symbols_to_delete);
                                        temp_next = params.temp + 0.3f;
                                    }
                                }
                            }
                        }
                        if (utf8_length(last_output_buffer) > 1000) {
                            last_output_buffer = utf8_substr(last_output_buffer, 100,
                                utf8_length(last_output_buffer) - 100);
                        }
                        last_output_buffer += out_token_str;
                    }

                    // --- 23.16.8.10. Loop detection ---
                    // WHY: Используем antiprompt_accumulator (который зеркалит visible_token),
                    // а не token_accumulator (сырые токены). Сырые токены содержат байтовые
                    // артефакты и служебные символы, которые искажают картину повторов.
                    // Видимый текст — это то, что реально видит пользователь и что пойдет в TTS.
                    loop_check_counter++;
                    bool run_loop_check =
                        (loop_check_counter % LOOP_CHECK_INTERVAL == 0);
                    if (run_loop_check) {
                        std::vector<std::string> recent_chars =
                            utf8_split_chars(antiprompt_accumulator);
                        
                        const size_t RECENT_N = recent_chars.size();
                        if (RECENT_N > 128) {
                            recent_chars.erase(recent_chars.begin(),
                                            recent_chars.begin() + (RECENT_N - 128));
                        }
                        const size_t N = recent_chars.size();
                        bool pattern_found = false;
                        std::string pattern_str;
                        size_t pattern_count = 0;
                        const size_t max_len = std::min<size_t>(12, N / 3);
                        for (size_t len = 6; len <= max_len; ++len) {
                            for (size_t start = 0;
                                start + len * 3 <= N && start <= N / 2; ++start) {
                                size_t count = 0;
                                size_t pos = start;
                                while (pos + len <= N) {
                                    bool match = true;
                                    for (size_t k = 0; k < len; ++k) {
                                        if (recent_chars[pos + k] !=
                                            recent_chars[start + k]) {
                                            match = false;
                                            break;
                                        }
                                    }
                                    if (match) { count++; pos += len; }
                                    else       { pos++; }
                                }
                                if (count >= 4) {
                                    pattern_found = true;
                                    for (size_t k = 0; k < len; ++k)
                                        pattern_str += recent_chars[start + k];
                                    pattern_count = count;
                                    break;
                                }
                            }
                            if (pattern_found) break;
                        }
                        if (pattern_found) {
                            loop_detection_counter++;
                            tokens_since_last_loop = 0;
                            if (params.verbose) {
                                fprintf(stderr,
                                    "[Generation] Повтор '%s' (%zu)\n",
                                    pattern_str.c_str(), pattern_count);
                            }
                            if (loop_detection_counter >= 3) {
                                if (params.verbose) {
                                    fprintf(stderr,
                                        "[Generation] Стоп после %d срабатываний\n",
                                        loop_detection_counter);
                                }
                                done = true;
                                break;
                            }
                            if (loop_detection_counter >= 2) {
                                temp_next = params.temp + 0.3f;
                            }
                        } else {
                            tokens_since_last_loop++;
                            if (tokens_since_last_loop > 20) {
                                loop_detection_counter = 0;
                            }
                        }
                    }

                    // --- 23.16.8.11. Паттерны циклов ---
                    // WHY: хардкод «ineline/olen/elin/linelin» удалён —
                    // остаток под конкретную прошлую персону (нарушал
                    // принцип «код не знает персоны»): любое имя с
                    // «елин»/«olen» (Ангелина, Олена, Галина) рвало ответ
                    // на первом же токене. Повторы покрывают seqrep
                    // (23.16.8.9) и loop detection (23.16.8.10).

                    // --- 23.16.8.12. Повтор одного символа ---
                    if (out_token_str.length() > 10) {
                        bool all_same = true;
                        for (size_t i = 1; i < out_token_str.length(); ++i) {
                            if (out_token_str[i] != out_token_str[0]) {
                                all_same = false; break;
                            }
                        }
                        if (all_same) {
                            if (params.verbose)
                                fprintf(stderr,
                                    "[Generation] Повтор символов '%s'\n",
                                    out_token_str.c_str());
                            done = true;
                            break;
                        }
                    }
                }
            }
        }
        // ====================================================================
        // КОНЕЦ ЦИКЛА ГЕНЕРАЦИИ
        // ====================================================================

        // ====================================================================
        // 23.17. ЗАВЕРШЕНИЕ ГЕНЕРАЦИИ
        // ====================================================================
        // Назначение: финальная отправка остатка в TTS, обработка прерывания,
        //   закрытие assistant turn (E2), сохранение сессии, статистика,
        //   печать приглашения.
        // Инварианты:
        //   • При was_interrupted_final — text_to_speak = "", audio.clear().
        //   • При !was_interrupted_final — enqueue_tts остатка, append_status("tts").
        //   • E2: close_assistant_turn вызывается при !was_interrupted_final
        //     ИЛИ при local_reason == MANUAL_STOP. Для VAD_SPEECH/HOTKEY_STOP
        //     snapshot сохранён без <|eot_id|>, auto-continue восстановит
        //     как было — close НЕ вызывается (И2).
        //   • g_interrupt_reason/processed сбрасываются.
        //   • g_bot_state = IDLE.
        if (!tts_smart_buffer.empty()) {
            int open_p = 0, open_b = 0, open_c = 0;
            for (char c : tts_smart_buffer) {
                if (c == '(') open_p++; else if (c == ')') open_p--;
                else if (c == '[') open_b++; else if (c == ']') open_b--;
                else if (c == '{') open_c++; else if (c == '}') open_c--;
            }
            if (open_p <= 0 && open_b <= 0 && open_c <= 0) {
                text_to_speak = tts_smart_buffer + text_to_speak;
            } else {
                if (params.verbose) {
                    fprintf(stderr,
                        "[TTS] Финальный фрагмент с незакрытой скобкой, отброшен: '%s'\n",
                        tts_smart_buffer.c_str());
                }
            }
            tts_smart_buffer.clear();
        }

        // WHY: сброс остатка байтового буфера. Если генерация завершилась
        // или прервана, а в pending_utf8_bytes остались неполные байты —
        // они уже не будут дополнены. Очищаем, чтобы не «перетекли» в
        // следующий ход.
        pending_utf8_bytes.clear();
        // WHY: в буфере по построению лежит ТОЛЬКО неполный префикс
        // маркера. Ход закончился — продолжения не будет, печатать и
        // озвучивать огрызок нечего. Молча сбрасываем, чтобы он не
        // «перетёк» в следующий ход.
        InterruptReason local_reason = g_interrupt_reason.load();
        bool was_interrupted_final = (local_reason != InterruptReason::NONE ||
                                        g_interrupt_processed.load());
        // WHY: в буфере лежит неполный префикс антипромпта, а это не только
        // разметка: "Эмма" — тоже префикс "Эмма:". Молчаливый сброс съедал
        // последнее слово ответа («Меня зовут Эмма») — оно не попадало ни в
        // консоль, ни в TTS. Признак служебного огрызка — '<' или '|': такой
        // хвост дропаем и логируем. Обычный текст дописываем в хвост хода ДО
        // финального enqueue ниже. При прерывании не дописываем: статус
        // [int]/[stop] уже напечатан в 23.16.1, второй префикс был бы мусором.
        if (!pending_visible_tail.empty()) {
            const bool looks_like_markup =
                pending_visible_tail.find('<') != std::string::npos ||
                pending_visible_tail.find('|') != std::string::npos;
            if (!looks_like_markup && !was_interrupted_final) {
                {
                    std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
                    if (!bot_prefix_printed) {
                        print_bot_prefix(current_bot_name);
                        bot_prefix_printed = true;
                    }
                    printf("%s", pending_visible_tail.c_str());
                    fflush(stdout);
                }
                text_to_speak += pending_visible_tail;
                full_response_text += pending_visible_tail;
                antiprompt_accumulator += pending_visible_tail;
            } else if (params.verbose) {
                fprintf(stderr, "[HoldBack] Отброшен хвост: '%s'\n",
                        pending_visible_tail.c_str());
            }
            pending_visible_tail.clear();
        }
        if (was_interrupted_final) {
            text_to_speak = "";
            // WHY: guarded clear — кольцевой буфер стирается ТОЛЬКО когда
            // пользователь не говорит. При HOTKEY_STOP/MANUAL_STOP во время
            // активной речи (g_speech_active) прежний безусловный clear()
            // срезал начало фразы («со второго слова»). Для VAD_SPEECH
            // поведение прежнее: речь активна — буфер не трогаем.
            if (!g_speech_active.load()) audio.clear();
            g_interrupt_reason.store(InterruptReason::NONE);
            g_interrupt_processed.store(false);
            g_bot_state.store(BotState::IDLE);
        }

        if (!was_interrupted_final) {
            if (!text_to_speak.empty()) {
                if (g_interrupt_reason.load() == InterruptReason::NONE &&
                    !g_tts_muted.load()) {
                    wait_for_tts_idle();
                    enqueue_tts(make_tts_req(text_to_speak));
                }
            }

            if (bot_prefix_printed) {
                append_status_to_current_line("tts", C_TTS);
            } else {
                std::lock_guard<std::recursive_mutex> lock(g_console_mutex);
                printf("\n");
                fflush(stdout);
            }
            bot_prefix_printed = false;
        } else {
            bot_prefix_printed = false;
        }

        // E2: закрываем assistant turn. При normal — всегда. При
        // MANUAL_STOP — тоже (clear_pending_and_snapshot в 23.9 уже
        // сбросил snapshot, auto-continue не восстановит). При
        // VAD_SPEECH/HOTKEY_STOP — snapshot сохранён без <|eot_id|>,
        // auto-continue восстановит как было — НЕ закрываем (И2).
        if (!was_interrupted_final || local_reason == InterruptReason::MANUAL_STOP) {
            std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
            llama_context* active = g_ctx_llama_atomic.load();
            if (active) close_assistant_turn(active);
        }

        if (was_interrupted_final) {
            // Прерывание могло прийти ПОСЛЕ последнего прохода 23.16.1
            // (между выходом из цикла и этой строкой) — очередь ещё не
            // почищена. Без этой строки бот доигрывал поставленные чанки
            // поверх речи пользователя.
            clear_tts_queue();
            g_cancel_tts_requests.store(false);
            if (!g_tts_muted.load()) {
                std::string dummy2;
                allow_xtts_file(dummy2, 1);
            }
        }
        // WHY: audio.clear() стирает кольцевой буфер ЦЕЛИКОМ. Если
        // пользователь уже начал следующую фразу (пока бот договаривал),
        // без проверки мы срежем её начало — симптом "распознаёт со
        // второго слова". Чистим только когда речи нет; при активной
        // речи буфер не трогаем — захват идёт от speech_start_ms (И6).
        if (!was_interrupted_final && !g_speech_active.load()) audio.clear();

        // --- 23.18. Сохранение сессии после хода ---
        if (!path_session.empty() && !was_interrupted_final) {
            std::shared_lock<std::shared_mutex> rlock(g_llama_rw_mutex);
            llama_context* active_ctx = g_ctx_llama_atomic.load();
            if (active_ctx) {
                if (session_tokens.size() > embd_inp.size()) {
                    session_tokens.resize(embd_inp.size());
                }
                llama_state_save_file(active_ctx, path_session.c_str(),
                    session_tokens.data(), session_tokens.size());
            }
        }

        // --- 23.19. Статистика (verbose) ---
        llama_end_time = get_current_time_ms();
        if (params.verbose) {
            llama_time_input = llama_start_generation_time - llama_start_time;
            llama_time_output = llama_end_time - llama_start_generation_time;
            llama_time_total = llama_end_time - llama_start_time;
            printf("\n[Context: %d/%d. Tokens: %d in + %d out. "
                   "Input %.3f s + output %.3f s = total: %.3f s]\n",
                n_past, n_ctx, input_tokens_count, new_tokens,
                llama_time_input, llama_time_output, llama_time_total);
            printf("[Whisper: %d транскрипций за сессию]\n",
                g_transcription_count.load());
            double input_speed = (llama_time_input > 0.001) ?
                static_cast<double>(input_tokens_count) / llama_time_input : 0.0;
            double output_speed = (llama_time_output > 0.001) ?
                static_cast<double>(new_tokens) / llama_time_output : 0.0;
            printf("[Speed: input %.2f t/s + output %.2f t/s]\n",
                input_speed, output_speed);
        }

        g_interrupt_reason.store(InterruptReason::NONE);
        g_interrupt_processed.store(false);
        g_bot_state.store(BotState::IDLE);
        llama_start_generation_time = 0.0;
        { std::lock_guard<std::mutex> lock(g_hotkey_pressed_mutex); g_hotkey_pressed = ""; }

        update_console_title(current_bot_name, "Listening");

        // --- 23.20. Печать нового приглашения пользователя ---
        if (!g_shutting_down.load()) {
            print_user_prompt(params.person);
        }

        fflush(stdout);
    }
    // ========================================================================
    // КОНЕЦ ОСНОВНОГО ЦИКЛА while (is_running)
    // ========================================================================

    // ========================================================================
    // 24. ЗАВЕРШЕНИЕ РАБОТЫ
    // ========================================================================
    // Назначение: корректно остановить все фоновые потоки, освободить
    //   ресурсы, напечатать статистику.
    //
    // Порядок:
    //   1) g_shutting_down = true, g_cancel_tts_requests = true — чтобы
    //      TTS-воркер не ждал HTTP до 60 секунд.
    //   2) audio_thread.join() — дождаться завершения Whisper.
    //   3) tts_worker.join() — дождаться завершения HTTP.
    //   4) audio.pause() / clear().
    //   5) input_thread.join() — readline не прерывается, но флаг
    //      keyboard_input_running = false.
    //   6) shortcut_thread.join().
    //   7) whisper_print_timings / llama_perf_context_print.
    //   8) Освобождение: ctx_llama, smpl, smpl_high_temp, smpl_regen,
    //      batch, model_llama, backend.
    //
    // Инварианты:
    //   • Порядок остановки важен: audio_thread первым — иначе TTS-воркер
    //     может получить запрос после clear_tts_queue.
    //   • smpl_regen может быть nullptr (при temp <= 0) — проверять.
    //   • g_ctx_llama_atomic.store(nullptr) — до llama_free, чтобы
    //     другие потоки не получили dangling pointer.
    if (params.verbose) printf("Cleaning up TTS threads...\n");
    g_shutting_down.store(true);
    g_cancel_tts_requests.store(true);
    g_tts_queue_cv.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // --- 24.1. Остановка audio-потока ---
    if (audio_thread.joinable()) {
        for (int i = 0; i < 60 && g_audio_thread_running.load(); i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (g_audio_thread_running.load() && params.verbose) {
            fprintf(stderr, "[AudioInput] Поток ещё работает, ждём transcribe...\n");
        }
        audio_thread.join();
        if (params.verbose) printf("[AudioInput] Thread stopped\n");
    }

    // --- 24.2. Остановка TTS-воркера ---
    g_tts_worker_running.store(false);
    g_tts_queue_cv.notify_all();
    if (tts_worker.joinable()) tts_worker.join();

    // --- 24.3. Остановка аудио и очистка очереди ---
    audio.pause();
    audio.clear();

    // --- 24.4. Остановка клавиатурного потока ---
    // F5: input_thread может висеть в readline (getwchar/getline).
    // keyboard_input_running = false проверяется только между вызовами
    // readline. Это известное ограничение: для полного shutdown нужно
    // нажать Enter в консоли. Не баг, не трогаем.
    keyboard_input_running.store(false);
    if (input_thread.joinable()) input_thread.join();

    // --- 24.5. Остановка потока горячих клавиш ---
    g_shortcut_thread_running.store(false);
    if (shortcut_thread.joinable()) shortcut_thread.join();

    audio.pause();

    // --- 24.6. Статистика Whisper и LLaMA ---
    whisper_print_timings(ctx_wsp);
    if (ctx_llama) llama_perf_context_print(ctx_llama);

    // --- 24.7. Освобождение ресурсов ---
    // Сначала обнуляем атомарный указатель — другие потоки уже остановлены,
    // но это гарантия от dangling pointer.
    g_ctx_llama_atomic.store(nullptr);

    whisper_free(ctx_wsp);

    if (smpl) {
        llama_perf_sampler_print(smpl);
        llama_sampler_free(smpl);
    }
    if (smpl_high_temp) llama_sampler_free(smpl_high_temp);
    if (smpl_regen) llama_sampler_free(smpl_regen);

    llama_batch_free(batch);
    llama_free(ctx_llama);
    llama_model_free(model_llama);
    llama_backend_free();

    if (params.verbose) printf("Goodbye!\n");
    return 0;
}


// ============================================================================
// 25. ТОЧКИ ВХОДА
// ============================================================================
// Назначение:
//   Windows: wmain, принимает UTF-16LE argv и конвертирует в UTF-8
//            (кириллица в путях к моделям).
//   POSIX:   обычный main.
//
// Инварианты:
//   • curl_global_init обязателен до первого использования libcurl.
//   • console::init(true, true) включает UTF-8 ввод/вывод и «продвинутый»
//     режим отображения.
//   • atexit() гарантирует очистку консоли и curl.
//   • TALK_LLAMA_VERBOSE=1 (или true) — включает verbose без аргументов.
// Используется: ОС.

#if _WIN32
int wmain(int argc, const wchar_t** argv_UTF16LE) {
    // WHY: TALK_LLAMA_VERBOSE=1 включает verbose без аргументов — как в
    // main() на POSIX. Без этого обещание из секции 25 не работало
    // на Windows. stdlib.h приходит через common-sdl.h (SDL_stdinc.h).
    const char* verbose_env = getenv("TALK_LLAMA_VERBOSE");
    if (verbose_env && (std::string(verbose_env) == "1" ||
                        std::string(verbose_env) == "true"))
        g_verbose_mode.store(true);
    console::init(true, true);
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
        std::cerr << "Failed to initialize libcurl" << std::endl;
        console::cleanup();
        return 1;
    }
    atexit([] {
        console::cleanup();
        curl_global_cleanup();
    });

    std::vector<std::string> buffer(argc);
    std::vector<char*> argv_UTF8(argc);
    for (int i = 0; i < argc; ++i) {
        buffer[i] = console::UTF16toUTF8(argv_UTF16LE[i]);
        argv_UTF8[i] = &buffer[i][0];
    }
    return run(argc, argv_UTF8.data());
}
#else
int main(int argc, const char** argv_UTF8) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
        std::cerr << "Failed to initialize libcurl" << std::endl;
        return 1;
    }
    const char* verbose_env = std::getenv("TALK_LLAMA_VERBOSE");
    if (verbose_env && (std::string(verbose_env) == "1" ||
                        std::string(verbose_env) == "true"))
        g_verbose_mode.store(true);
    console::init(true, true);
    atexit([] {
        console::cleanup();
        curl_global_cleanup();
    });
    return run(argc, argv_UTF8);
}
#endif   