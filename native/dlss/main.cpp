// Face Studio's streaming front end for 2600th/dlss5-video-player v0.30.0.
// Use the upstream renderer, guide generator, file lock and session evidence.
// FSNR1: reset byte and BGRA. FSNR2 adds frame time (ms) and full-size
// float4 guides (previous minus current pixel XY, device Z, reserved).
#include "D3D12Renderer.h"
#include "DLSSBackend.h"
#include "Log.h"
#include "NeuralPreflight.h"
#include "NeuralSettings.h"
#include "OfflineNeuralRenderer.h"
#include "PlatformPaths.h"
#include "ReShadeConfig.h"
#include "RuntimeLock.h"
#include "RuntimePolicy.h"
#include "TemporalGuides.h"

#include <windows.h>
#include <mfapi.h>
#include <fcntl.h>
#include <io.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string_view>
#include <fstream>
#include <thread>
#include <vector>

namespace
{
constexpr unsigned side = 768;
constexpr double rate = 30.;
constexpr size_t bytes = side * side * 4;
constexpr int restart = 24;

int fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    return 1;
}

int serve(HWND window, const std::filesystem::path &runtime, FILE *pipe,
          const neural_runtime::Runtime &selected, bool geometry)
{
    const auto [gw, gh] =
        geometry ? std::pair{side, side} : TemporalGuideGenerator::AnalysisGrid(side, side, rate);
    auto renderer = MakeD3D12Renderer();
    if (!renderer)
        return fail("No D3D12 renderer.");
    renderer->SetPresentTearing(true);
    if (!renderer->Initialize(window, side, side, side, side, gw, gh, DefaultNeuralCarrierQuality(),
                              false, true))
        return fail("Cannot initialize DLSS on the selected GPU. Check the RTX driver.");
    renderer->SetDLSS(true);
    TemporalGuideGenerator guides;
    GuideFrame guide;
    if (geometry)
    {
        guide.gridW = guide.gridH = side;
        // In v0.30 this flag selects the hardware flow override. Leaving it
        // off makes PSExpandGuides copy our RG at 1:1 and PSWriteDepth use B.
        // No video-derived motion or depth is generated on this path.
        guide.motionVectors = false;
        LOG("Face Studio guide override: engine motion in input pixels (current to previous), "
            << "device Z [0,1], " << gw << "x" << gh
            << ". Hardware flow initialized by the player is bypassed for every frame.");
        guide.guideGridRGBA32F.resize(side * side * 4);
        for (size_t i = 2; i < guide.guideGridRGBA32F.size(); i += 4)
            guide.guideGridRGBA32F[i] = 1.f;
    }
    CapturedVideoFrame output;
    std::vector<uint8_t> pixels(bytes);
    uint64_t number = 0;
    uint32_t generation = 0;
    int64_t pts = 0;
    float frameMs = static_cast<float>(1000. / rate);
    auto evaluate = [&](bool reset, bool capture) {
        if (reset)
            ++generation;
        if (number)
            pts += static_cast<int64_t>(frameMs * 10000.);
        const FrameIdentity id{number, geometry ? pts : static_cast<int64_t>(number * 1e7 / rate),
                               1,      geometry ? generation : 0u,
                               0,      reset ? HistoryReset::FirstFrame : HistoryReset::None};
        ++number;
        if (geometry)
        {
            guide.id = id;
            guide.hasHistory = !reset;
        }
        else if (!guides.Generate(pixels.data(), bytes, side, side, side, side, rate, id, guide))
            return false;
        if (!capture)
            return renderer->RenderFrame(pixels.data(), bytes, id, guide, frameMs);
        return renderer->RenderFrameForCache(pixels.data(), bytes, id, guide, frameMs, output) &&
               output.id.SameSource(id) && output.pixels.size() == bytes && output.width == side &&
               output.height == side;
    };

    // The first few successful carrier renders can precede neural rendering.
    // Only warm-up patterns go through until the add-on reports feature 18.
    for (unsigned i = 0; i < side * side; ++i)
    {
        pixels[4 * i] = static_cast<uint8_t>(i % side);
        pixels[4 * i + 1] = static_cast<uint8_t>(i / side);
        pixels[4 * i + 2] = 128;
        pixels[4 * i + 3] = 255;
    }
    auto evidence = [&] {
        return ParseNeuralRuntimeEvidence(ReadNeuralRuntimeSessionLogSnapshot(runtime));
    };
    bool ready = false;
    for (unsigned i = 0; i < 120; ++i)
    {
        if (i == 60)
            renderer->RequestDLSSRecreate();
        if (!evaluate(i == 0, false))
            return fail("DLSS failed to evaluate a warm-up frame.");
        if (i % 4 != 3)
            continue;
        const auto status = evidence();
        if (status.laterFailure)
            return fail("DLSS 5 neural runtime reported an evaluation failure.");
        if (renderer->LastFrameUsedDLSS() && status.Valid())
        {
            ready = true;
            break;
        }
    }
    if (!ready)
        return fail("DLSS 5 feature 18 was not confirmed. Check the runtime and GPU driver.");
    std::ifstream log(ResolveNeuralRuntimeLogPath(runtime), std::ios::binary);
    const std::string lines{std::istreambuf_iterator<char>(log), {}};
    const auto banner = ParseNeuralRuntimeBanner(lines);
    const auto version = LockedFileVersion(EmbeddedRuntimeLock(), selected.file);
    if (!NeuralRuntimeFileRefusal(banner, runtime, selected.file, selected.version, version).empty())
        return fail("The loaded neural runtime differs from the verified version.");
    if (fprintf(pipe, "FSNR%d %u\n", geometry ? 2 : 1, side) < 0 || fflush(pipe))
        return 1;
    guides.Reset();
    for (;;)
    {
        const int reset = getchar();
        if (reset == EOF)
            return 0;
        if ((reset != 0 && reset != 1) || fread(pixels.data(), 1, bytes, stdin) != bytes)
            return fail("Incomplete frame packet.");
        if (geometry)
        {
            auto &data = guide.guideGridRGBA32F;
            if (fread(&frameMs, sizeof(float), 1, stdin) != 1 || !std::isfinite(frameMs) ||
                frameMs <= 0 || frameMs > 1000 ||
                fread(data.data(), sizeof(float), data.size(), stdin) != data.size())
                return fail("Missing or truncated geometry guides.");
            for (size_t i = 0; i < data.size(); i += 4)
            {
                if (!(std::abs(data[i]) <= side * 2 && std::abs(data[i + 1]) <= side * 2 &&
                      data[i + 2] >= 0.f && data[i + 2] <= 1.f))
                    return fail("Invalid geometry vector or depth.");
                if (reset)
                    data[i] = data[i + 1] = 0.f;
            }
        }
        if (!evaluate(reset != 0, true) || !renderer->LastFrameUsedDLSS())
            return fail("DLSS stopped processing frames.");
        if ((number % 30 == 0 || reset) && !evidence().Valid())
            return fail("DLSS 5 session lost neural confirmation.");
        if (fwrite(output.pixels.data(), 1, bytes, pipe) != bytes || fflush(pipe))
            return 1;
    }
}
} // namespace

int main(int argc, char **argv)
{
    const bool geometry = argc == 2 && std::string_view(argv[1]) == "--geometry";
    if (argc != 1 && !geometry)
        return fail("Unknown renderer option.");
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    // NGX writes diagnostics to stdout. Keep them out of the binary stream.
    FILE *pipe = _fdopen(_dup(_fileno(stdout)), "wb");
    FILE *sink = nullptr;
    if (!pipe || freopen_s(&sink, "NUL", "w", stdout))
        return fail("Cannot open frame stream.");
    SetStdHandle(STD_OUTPUT_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stdout))));
    const auto dir = platform_paths::ModuleDirectory();
    if (!dir)
        return fail("Missing runtime location.");
    const auto &lock = EmbeddedRuntimeLock();
    const auto unknown = FindUnlockedRuntimeModules(*dir, lock);
    if (!unknown || !unknown->empty() || !RuntimeLockSatisfied(VerifyRuntimeLock(*dir, lock)))
        return fail("Runtime does not match the v0.30.0 release.");
    const auto gpu = DetectHighPerformanceGpu();
    if (gpu.vendorId != 0x10de)
        return fail("DLSS 5 requires an NVIDIA RTX GPU.");
    if (ClassifyNeuralDriver(gpu.driverVersion) == NeuralDriverSupport::BelowFloor)
        return fail("DLSS 5 requires driver 610.47 or newer.");
    const NeuralSettings settings;
    const auto &selected = neural_runtime::Select(gpu.generation, settings.previousRuntime);
    const auto overrides = NeuralAddonOverridesFor(settings, selected);
    const auto config = ConfigureNeuralAddon(*dir / L"ReShade.ini", true, overrides);
    if (!config.ok || !config.addonEnabled)
        return fail("Invalid renderer configuration.");
    if (config.changed)
        return restart;
    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED)) || FAILED(MFStartup(MF_VERSION)))
        return fail("Could not start Windows Media Foundation.");
    HWND window = CreateWindowExW(WS_EX_TOOLWINDOW, L"STATIC", L"", WS_POPUP, 0, 0, 16, 16, nullptr,
                                  nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!window)
        return fail("Could not initialize the hidden D3D12 window.");
    int result = 1;
    const DWORD owner = GetCurrentThreadId();
    std::jthread thread([&] {
        try
        {
            result = serve(window, *dir, pipe, selected, geometry);
        }
        catch (const std::exception &ex)
        {
            result = fail(ex.what());
        }
        PostThreadMessageW(owner, WM_QUIT, 0, 0);
    });
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    thread.join();
    DestroyWindow(window);
    MFShutdown();
    CoUninitialize();
    return result;
}
