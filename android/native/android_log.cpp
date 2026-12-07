// stdout and stderr to logcat (tag "vp2s"): the runner and the engine report on stderr, which Android drops.
// Started when libmain.so loads, before SDL_main.
#include <android/log.h>

#include <cstdio>
#include <pthread.h>
#include <unistd.h>

namespace
{
    int g_pipe[2] = {-1, -1};

    void *pump(void *)
    {
        char buffer[4096];
        size_t used = 0;
        for (;;)
        {
            const ssize_t got = read(g_pipe[0], buffer + used, sizeof(buffer) - 1 - used);
            if (got <= 0)
                break;
            used += size_t(got);
            size_t start = 0;
            for (size_t i = 0; i < used; ++i)
                if (buffer[i] == '\n')
                {
                    buffer[i] = '\0';
                    __android_log_write(ANDROID_LOG_INFO, "vp2s", buffer + start);
                    start = i + 1;
                }
            if (start == 0 && used == sizeof(buffer) - 1)
            {
                buffer[used] = '\0';
                __android_log_write(ANDROID_LOG_INFO, "vp2s", buffer);
                used = 0;
            }
            else if (start > 0)
            {
                for (size_t i = start; i < used; ++i)
                    buffer[i - start] = buffer[i];
                used -= start;
            }
        }
        return nullptr;
    }

    __attribute__((constructor)) void redirect()
    {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::setvbuf(stderr, nullptr, _IONBF, 0);
        if (pipe(g_pipe) != 0)
            return;
        dup2(g_pipe[1], STDOUT_FILENO);
        dup2(g_pipe[1], STDERR_FILENO);
        pthread_t thread;
        if (pthread_create(&thread, nullptr, pump, nullptr) == 0)
            pthread_detach(thread);
    }
}
