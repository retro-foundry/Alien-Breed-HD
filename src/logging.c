/*
 * logging.c - Runtime log sink setup
 *
 * Normal output goes to ab3d.log beside the executable. Native ports also
 * register a fatal-error display that remains visible after redirection.
 */

#include "logging.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef AB3D_DOS
#include <dpmi.h>
#elif defined(AB3D_AMIGA)
#include <exec/memory.h>
#include <proto/exec.h>
#endif
#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
#include <unistd.h>
#endif

#include <SDL.h>

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#endif

#if !defined(__EMSCRIPTEN__)
static FILE *g_log_stdout = NULL;
static FILE *g_log_stderr = NULL;
#endif
static int g_log_ready = 0;
static char g_log_path[1024] = "ab3d.log";
static void (*g_fatal_handler)(const char *message);

static int ab3d_log_is_suppressed(const char *fmt)
{
    if (!fmt) return 0;
    if (strncmp(fmt, "[AUDIO]", 7) == 0) return 1;
    if (strncmp(fmt, "[IO]", 4) == 0) return 1;
    if (strncmp(fmt, "[SB]", 4) == 0) return 1;
    if (strncmp(fmt, "[LEVEL]", 7) == 0) return 1;
    if (strncmp(fmt, "[3DOBJ]", 7) == 0) return 1;
    if (strncmp(fmt, "SetupGame complete", 18) == 0) return 1;
    return 0;
}

#if !defined(__EMSCRIPTEN__)
static void ab3d_log_build_path(void)
{
    char *base = SDL_GetBasePath();
    if (!base || !base[0]) {
        if (base) SDL_free(base);
        snprintf(g_log_path, sizeof(g_log_path), "ab3d.log");
        return;
    }

    snprintf(g_log_path, sizeof(g_log_path), "%sab3d.log", base);
    SDL_free(base);
}
#endif

int ab3d_log_init_file(void)
{
    if (g_log_ready) return 1;

#if defined(__EMSCRIPTEN__)
    /* Keep stdout/stderr on Emscripten's default streams so output reaches Module.print / console. */
    snprintf(g_log_path, sizeof(g_log_path), "(browser console)");
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    g_log_ready = 1;
    return 1;
#else

    ab3d_log_build_path();

#if defined(_WIN32) || defined(_WIN64)
    /* Detach from any inherited console; this build is file-log only. */
    FreeConsole();
#endif

    g_log_stdout = freopen(g_log_path, "w", stdout);
    if (!g_log_stdout) {
        return 0;
    }

#if defined(AB3D_DOS) || defined(AB3D_AMIGA)
    /* Share the file handle's offset so teardown cannot overwrite a fatal error. */
    if (dup2(fileno(stdout), fileno(stderr)) < 0) return 0;
    g_log_stderr = stderr;
#else
    g_log_stderr = freopen(g_log_path, "a", stderr);
    if (!g_log_stderr) return 0;
#endif

    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    g_log_ready = 1;
    fprintf(stdout, "[LOG] Writing output to: %s\n", g_log_path);
    return 1;
#endif
}

void ab3d_log_shutdown(void)
{
    if (stdout) fflush(stdout);
    if (stderr) fflush(stderr);
#ifdef AB3D_DOS
    if (g_log_ready) (void)fsync(fileno(stdout));
#endif
}

const char *ab3d_log_path(void)
{
    return g_log_path;
}

int ab3d_log_file_ready(void)
{
    return g_log_ready && !ferror(stdout) && !ferror(stderr);
}

void ab3d_set_fatal_handler(void (*handler)(const char *message))
{
    g_fatal_handler = handler;
}

_Noreturn void ab3d_fatal(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
    ab3d_log_shutdown();

    if (g_fatal_handler) {
        char message[768];
        va_start(args, fmt);
        vsnprintf(message, sizeof(message), fmt, args);
        va_end(args);
        void (*handler)(const char *) = g_fatal_handler;
        g_fatal_handler = NULL;
        handler(message);
    }
    exit(EXIT_FAILURE);
}

_Noreturn void ab3d_out_of_memory(const char *purpose, size_t bytes)
{
    if (!bytes) ab3d_fatal("[MEMORY] Not enough memory for %s.", purpose);
    unsigned long kib = (unsigned long)(bytes/1024 + (bytes%1024 != 0));
#ifdef AB3D_AMIGA
    ab3d_fatal("[MEMORY] Insufficient Fast RAM for %s.\n"
               "Requested: %lu KiB (%lu bytes).\nAvailable: %lu KiB. Largest block: %lu KiB.\n"
               "Free Fast RAM or choose a smaller RTG mode.",
               purpose, kib, (unsigned long)bytes, (unsigned long)(AvailMem(MEMF_FAST)/1024),
               (unsigned long)(AvailMem(MEMF_FAST|MEMF_LARGEST)/1024));
#elif defined(AB3D_DOS)
    __dpmi_free_mem_info info;
    if (__dpmi_get_free_memory_information(&info) == 0) {
        ab3d_fatal("[MEMORY] Not enough memory for %s.\nRequested: %lu KiB (%lu bytes).\n"
                   "DPMI free: %lu KiB. Largest block: %lu KiB.\n"
                   "Free RAM, use a smaller video mode or add memory.",
                   purpose, kib, (unsigned long)bytes, info.total_number_of_free_pages*4,
                   info.largest_available_free_block_in_bytes/1024);
    }
#endif
    ab3d_fatal("[MEMORY] Not enough memory for %s (%lu KiB, %lu bytes requested).",
               purpose, kib, (unsigned long)bytes);
}

int ab3d_log_printf(const char *fmt, ...)
{
    int out;
    va_list ap;

    if (ab3d_log_is_suppressed(fmt)) return 0;

    va_start(ap, fmt);
    out = vfprintf(stdout, fmt, ap);
    va_end(ap);

    fflush(stdout);
    return out;
}
