// Lets smf built by Clang 19 or newer run on an older LLVM or Intel OpenMP runtime, which a program may have
// loaded before smf (SMF_OPENMP_OLD_RUNTIMES). Clang calls this function after a loop with a dynamic schedule
// since version 19. It is empty in LLVM's runtime, and older runtimes do not have it.
#if defined(__clang__) && defined(_OPENMP)
extern "C"
#if !defined(_WIN32)
__attribute__((visibility("hidden")))
#endif
void __kmpc_dispatch_deinit(void* /*location*/, int /*thread*/) {}
#endif
