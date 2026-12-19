#ifndef LOGGING_H
#define LOGGING_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize log redirection to ab3d.log next to the executable.
 * Returns non-zero on success, 0 on failure. */
int ab3d_log_init_file(void);
int ab3d_log_file_ready(void);

/* Flush and close log file handles. Safe to call multiple times. */
void ab3d_log_shutdown(void);

/* Returns absolute path of active log file, or "ab3d.log" fallback. */
const char *ab3d_log_path(void);

/* printf-compatible logger used by #define printf ab3d_log_printf in source files. */
int ab3d_log_printf(const char *fmt, ...);

/* The native entry points register a visible error handler before startup.
 * Standalone tests and other platforms retain the diagnostic on stderr. */
void ab3d_set_fatal_handler(void (*handler)(const char *message));
#ifdef __cplusplus
[[noreturn]]
#else
_Noreturn
#endif
#if defined(__GNUC__)
__attribute__((format(__printf__, 1, 2), cold, noinline))
#endif
void ab3d_fatal(const char *fmt, ...);
#ifdef __cplusplus
[[noreturn]]
#else
_Noreturn
#endif
#if defined(__GNUC__)
__attribute__((cold, noinline))
#endif
void ab3d_out_of_memory(const char *purpose, size_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* LOGGING_H */
