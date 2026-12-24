#pragma once
#include <prisma/math.hpp>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#if __has_include(<dlfcn.h>)
#include <dlfcn.h>
#endif

namespace workbench {
// Intel Open Image Denoise (Apache 2.0) through its C interface, resolved at
// run time. Prisma builds and runs without it; only recipes that ask for it
// need the shared library. Set PRISMA_OIDN to its path if it is not on the
// loader path. The device and filter stay warm between renders.
class Oidn {
  using V = prisma::V;
  void *lib = nullptr, *device = nullptr, *rt = nullptr;
  int threads = 0;
  std::mutex lock;
  template <class F> F *get(const char *name) const {
#if __has_include(<dlfcn.h>)
    if (void *f = dlsym(lib, name))
      return reinterpret_cast<F *>(f);
#endif
    throw std::runtime_error(std::string("Open Image Denoise lacks ") + name);
  }
  void check() {
    const char *message = nullptr;
    if (get<int(void *, const char **)>("oidnGetDeviceError")(device, &message))
      throw std::runtime_error(std::string("Open Image Denoise: ") +
                               (message ? message : "failed"));
  }
  Oidn() {
#if __has_include(<dlfcn.h>)
    const char *chosen = std::getenv("PRISMA_OIDN");
    for (const char *name : {chosen, "libOpenImageDenoise.so.2", "libOpenImageDenoise.2.dylib",
                             "/opt/homebrew/lib/libOpenImageDenoise.2.dylib"}) {
      if (name && *name)
        lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
      if (lib || (name && name == chosen))
        break;
    }
#endif
    if (!lib)
      throw std::invalid_argument(
          "oidn needs Open Image Denoise 2.x: install it or set PRISMA_OIDN "
          "to the shared library, or use denoise instead");
  }
  void open(int count) {
    if (device && threads == count)
      return;
    if (rt)
      get<void(void *)>("oidnReleaseFilter")(rt);
    if (device)
      get<void(void *)>("oidnReleaseDevice")(device);
    rt = device = nullptr;
    device = get<void *(int)>("oidnNewDevice")(1); // CPU: same result on every run
    if (!device)
      throw std::runtime_error("cannot create an Open Image Denoise CPU device");
    get<void(void *, const char *, int)>("oidnSetDeviceInt")(device, "numThreads", count);
    get<void(void *, const char *, bool)>("oidnSetDeviceBool")(device, "setAffinity", false);
    get<void(void *)>("oidnCommitDevice")(device);
    check();
    rt = get<void *(void *, const char *)>("oidnNewFilter")(device, "RT");
    check();
    threads = count;
  }

public:
  Oidn(const Oidn &) = delete;
  Oidn &operator=(const Oidn &) = delete;
  static Oidn &shared() {
    static Oidn one;
    return one;
  }
  // Linear radiance in place, guided by mean first-hit albedo and normal.
  void filter(std::vector<V> &color, std::vector<V> &albedo, std::vector<V> &normal, int w,
              int workers) {
    std::lock_guard guard(lock);
    open(workers);
    auto image =
        get<void(void *, const char *, void *, int, size_t, size_t, size_t, size_t, size_t)>(
            "oidnSetSharedFilterImage");
    std::vector<V> out(color.size());
    const std::pair<const char *, V *> images[] = {{"color", color.data()},
                                                   {"albedo", albedo.data()},
                                                   {"normal", normal.data()},
                                                   {"output", out.data()}};
    for (auto [name, data] : images)
      image(rt, name, data, 3 /* FLOAT3 */, size_t(w), size_t(w), 0, sizeof(V), sizeof(V) * w);
    get<void(void *, const char *, bool)>("oidnSetFilterBool")(rt, "hdr", true);
    get<void(void *)>("oidnCommitFilter")(rt);
    get<void(void *)>("oidnExecuteFilter")(rt);
    check();
    color.swap(out);
  }
};
} // namespace workbench
