// Minimal Windows (MSVC target) compatibility layer for the Qwen4 C kernels.
// Only used when _WIN32 is defined; Linux and Android builds keep the real
// POSIX headers and functions.  The arithmetic code is not changed.
#ifndef Q4_WIN_COMPAT_H
#define Q4_WIN_COMPAT_H

#if defined(_WIN32)

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <windows.h>
#include <io.h>
#include <direct.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <malloc.h>

#ifndef ssize_t
typedef intptr_t ssize_t;
#endif
typedef long long q4_off_t;
#ifndef off_t
#define off_t q4_off_t
#endif

// ---------------------------------------------------------------- threads --
typedef HANDLE pthread_t;
typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
typedef CONDITION_VARIABLE pthread_cond_t;

static inline int pthread_mutex_init(pthread_mutex_t *m, const void *a) {
    (void)a;
    InitializeSRWLock(m);
    return 0;
}
static inline int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t *m) {
    AcquireSRWLockExclusive(m);
    return 0;
}
static inline int pthread_mutex_unlock(pthread_mutex_t *m) {
    ReleaseSRWLockExclusive(m);
    return 0;
}
static inline int pthread_cond_init(pthread_cond_t *c, const void *a) {
    (void)a;
    InitializeConditionVariable(c);
    return 0;
}
static inline int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    SleepConditionVariableSRW(c, m, INFINITE, 0);
    return 0;
}
static inline int pthread_cond_broadcast(pthread_cond_t *c) {
    WakeAllConditionVariable(c);
    return 0;
}
static inline int pthread_cond_signal(pthread_cond_t *c) {
    WakeConditionVariable(c);
    return 0;
}

typedef struct {
    void *(*fn)(void *);
    void *arg;
} Q4WinThreadStart;

static DWORD WINAPI q4_win_thread_entry(LPVOID p) {
    Q4WinThreadStart s = *(Q4WinThreadStart *)p;
    free(p);
    s.fn(s.arg);
    return 0;
}
static inline int pthread_create(pthread_t *t, const void *attr,
                                 void *(*fn)(void *), void *arg) {
    (void)attr;
    Q4WinThreadStart *s = (Q4WinThreadStart *)malloc(sizeof(*s));
    if (!s) return -1;
    s->fn = fn;
    s->arg = arg;
    *t = CreateThread(NULL, 0, q4_win_thread_entry, s, 0, NULL);
    if (!*t) {
        free(s);
        return -1;
    }
    return 0;
}
static inline int pthread_join(pthread_t t, void **ret) {
    (void)ret;
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
    return 0;
}
static inline int pthread_detach(pthread_t t) {
    CloseHandle(t);
    return 0;
}

// ------------------------------------------------------------------ time ----
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
static inline uint64_t q4_win_qpc_freq(void) {
    static uint64_t f = 0;
    if (!f) {
        LARGE_INTEGER li;
        QueryPerformanceFrequency(&li);
        f = (uint64_t)li.QuadPart;
    }
    return f;
}
static inline int q4_win_clock_gettime(int clk, struct timespec *ts) {
    (void)clk;
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    uint64_t freq = q4_win_qpc_freq();
    uint64_t sec = (uint64_t)c.QuadPart / freq;
    uint64_t rem = (uint64_t)c.QuadPart % freq;
    ts->tv_sec = (time_t)sec;
    ts->tv_nsec = (long)((double)rem * 1e9 / (double)freq);
    return 0;
}
#define clock_gettime q4_win_clock_gettime

static inline int usleep(unsigned int us) {
    Sleep((DWORD)((us + 999u) / 1000u));
    return 0;
}
static inline unsigned int sleep_sec(unsigned int s) {
    Sleep(s * 1000u);
    return 0;
}
#ifndef sleep
#define sleep(s) sleep_sec(s)
#endif

// ------------------------------------------------------------- file I/O ----
#ifndef O_BINARY
#define O_BINARY 0x8000
#endif
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#endif
static inline int q4_win_open(const char *path, int flags, ...) {
    return _open(path, flags | _O_BINARY);
}
#define open q4_win_open
#define close _close
#define lseek _lseeki64
#define unlink _unlink
#define mkdir(p, m) ((void)(m), _mkdir(p))
#define strcasecmp _stricmp
#define strncasecmp _strnicmp

static inline ssize_t q4_win_pread(int fd, void *buf, size_t len, off_t off) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    uint64_t uo = (uint64_t)off;
    ov.Offset = (DWORD)(uo & 0xffffffffu);
    ov.OffsetHigh = (DWORD)(uo >> 32);
    DWORD got = 0;
    BOOL ok = ReadFile(h, buf, (DWORD)len, &got, &ov);
    if (!ok) {
        DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        errno = EIO;
        return -1;
    }
    return (ssize_t)got;
}
#define pread q4_win_pread

#ifndef POSIX_FADV_WILLNEED
#define POSIX_FADV_WILLNEED 3
#endif
#ifndef POSIX_FADV_SEQUENTIAL
#define POSIX_FADV_SEQUENTIAL 2
#endif
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED 4
#endif
static inline int posix_fadvise(int fd, off_t off, off_t len, int adv) {
    (void)fd; (void)off; (void)len; (void)adv;
    return 0;
}
#ifndef MADV_WILLNEED
#define MADV_WILLNEED 3
#endif
static inline int madvise(void *addr, size_t len, int adv) {
    (void)addr; (void)len; (void)adv;
    return 0;
}
#ifndef AT_FDCWD
#define AT_FDCWD -100
#endif
static inline int utimensat(int fd, const char *path,
                            const struct timespec *times, int flags) {
    (void)fd; (void)times; (void)flags;
    HANDLE h = CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE)
        h = CreateFileA(path, FILE_WRITE_ATTRIBUTES,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    SetFileTime(h, NULL, NULL, &ft);
    CloseHandle(h);
    return 0;
}

static inline int posix_memalign(void **memptr, size_t align, size_t size) {
    *memptr = _aligned_malloc(size, align);
    return *memptr ? 0 : ENOMEM;
}

static inline int setenv(const char *name, const char *value, int overwrite) {
    if (!overwrite) {
        size_t n = 0;
        if (_dupenv_s(NULL, &n, name) == 0 && n > 0) return 0;
    }
    return _putenv_s(name, value);
}

// --------------------------------------------------------------- dirent ----
struct q4_win_dirent {
    char d_name[260];
};
#define dirent q4_win_dirent
typedef struct q4_win_dir {
    HANDLE h;
    WIN32_FIND_DATAA fd;
    int started;
    struct q4_win_dirent de;
} Q4WinDir;
typedef Q4WinDir DIR;

static inline DIR *opendir(const char *path) {
    size_t n = strlen(path);
    char *pat = (char *)malloc(n + 3);
    if (!pat) return NULL;
    memcpy(pat, path, n);
    if (n == 0 || (path[n - 1] != '/' && path[n - 1] != '\\')) pat[n++] = '\\';
    pat[n++] = '*';
    pat[n++] = '\0';
    DIR *d = (DIR *)calloc(1, sizeof(*d));
    if (!d) { free(pat); return NULL; }
    d->h = FindFirstFileA(pat, &d->fd);
    free(pat);
    if (d->h == INVALID_HANDLE_VALUE) { free(d); return NULL; }
    d->started = 0;
    return d;
}
static inline struct q4_win_dirent *readdir(DIR *d) {
    if (!d) return NULL;
    if (!d->started) {
        d->started = 1;
    } else if (!FindNextFileA(d->h, &d->fd)) {
        return NULL;
    }
    snprintf(d->de.d_name, sizeof(d->de.d_name), "%s", d->fd.cFileName);
    return &d->de;
}
static inline int closedir(DIR *d) {
    if (!d) return 0;
    if (d->h != INVALID_HANDLE_VALUE) FindClose(d->h);
    free(d);
    return 0;
}

struct q4_win_stat {
    unsigned int st_mode;
    struct timespec st_mtim;
    long long st_size;
};
static inline int q4_win_stat(const char *path, struct q4_win_stat *st) {
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) return -1;
    st->st_mode = (fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? 0040000u : 0100000u;
    ULARGE_INTEGER ul;
    ul.LowPart = fad.ftLastWriteTime.dwLowDateTime;
    ul.HighPart = fad.ftLastWriteTime.dwHighDateTime;
    uint64_t ns100 = ul.QuadPart;
    uint64_t epoch = 116444736000000000ULL;
    uint64_t t = ns100 > epoch ? ns100 - epoch : 0;
    st->st_mtim.tv_sec = (time_t)(t / 10000000ULL);
    st->st_mtim.tv_nsec = (long)((t % 10000000ULL) * 100ULL);
    st->st_size = ((long long)fad.nFileSizeHigh << 32) | (long long)fad.nFileSizeLow;
    return 0;
}
static inline int q4_win_fstat(int fd, struct q4_win_stat *st) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) return -1;
    memset(st, 0, sizeof(*st));
    st->st_mode = 0100000u;
    st->st_size = (long long)sz.QuadPart;
    return 0;
}
#define stat q4_win_stat
#define fstat q4_win_fstat
#define S_ISREG(m) (((m) & 0170000u) == 0100000u)

#ifndef PROT_READ
#define PROT_READ 1
#endif
#ifndef MAP_PRIVATE
#define MAP_PRIVATE 2
#endif
#define MAP_FAILED ((void *)(intptr_t)-1)
static inline void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void)addr; (void)prot; (void)flags;
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return MAP_FAILED;
    uint64_t uo = (uint64_t)off;
    HANDLE map = CreateFileMappingA(h, NULL, PAGE_READONLY,
                                    (DWORD)(uo >> 32), (DWORD)(uo & 0xffffffffu), NULL);
    if (!map) return MAP_FAILED;
    void *p = MapViewOfFile(map, FILE_MAP_READ, (DWORD)(uo >> 32),
                            (DWORD)(uo & 0xffffffffu), len);
    CloseHandle(map);
    return p ? p : MAP_FAILED;
}
static inline int munmap(void *addr, size_t len) {
    (void)len;
    return addr ? (UnmapViewOfFile(addr) ? 0 : -1) : 0;
}

// ---------------------------------------------------------------- dlopen ----
#ifndef RTLD_NOW
#define RTLD_NOW 2
#endif
#ifndef RTLD_LOCAL
#define RTLD_LOCAL 0
#endif
static inline void *dlopen(const char *name, int flags) {
    (void)name; (void)flags;
    return NULL;
}
static inline void *dlsym(void *handle, const char *name) {
    (void)handle; (void)name;
    return NULL;
}
static inline char *dlerror(void) {
    return (char *)"dynamic loading is not available on the Windows host build";
}

#endif // _WIN32
#endif // Q4_WIN_COMPAT_H
