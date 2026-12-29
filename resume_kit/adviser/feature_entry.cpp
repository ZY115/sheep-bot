// Keep the archived geometry implementation byte-identical.
#ifndef _WIN32
#define __declspec(export_mode) __attribute__((visibility("default")))
#endif
#include "../partial/tower.cpp"
