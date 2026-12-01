#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct PointParticle {
  float x;
  float y;
  float vx;
  float vy;
};

constexpr wchar_t kWindowClass[] = L"CGParticlePreviewWindow";
constexpr UINT_PTR kSimulationTimer = 1;
std::vector<PointParticle> g_particles;
std::chrono::steady_clock::time_point g_lastFrame;
std::chrono::steady_clock::time_point g_fpsStart;
uint32_t g_frames = 0;

// Advances the sample particles with a bounded, deterministic mock force.
void updateParticles(float dt) {
  constexpr float left = 36.0F;
  constexpr float right = 764.0F;
  constexpr float top = 48.0F;
  constexpr float bottom = 564.0F;
  constexpr float gravity = 120.0F;

  for (PointParticle &particle : g_particles) {
    particle.vy += gravity * dt;
    particle.x += particle.vx * dt;
    particle.y += particle.vy * dt;

    if (particle.x < left || particle.x > right) {
      particle.x = std::clamp(particle.x, left, right);
      particle.vx *= -0.92F;
    }
    if (particle.y < top || particle.y > bottom) {
      particle.y = std::clamp(particle.y, top, bottom);
      particle.vy *= -0.82F;
    }
  }
}

// Draws the current point cloud and its simple simulation bounds.
void paintFrame(HWND window) {
  PAINTSTRUCT paint{};
  HDC dc = BeginPaint(window, &paint);
  RECT client{};
  GetClientRect(window, &client);
  const int width = client.right - client.left;
  const int height = client.bottom - client.top;
  if (width <= 0 || height <= 0) {
    EndPaint(window, &paint);
    return;
  }

  std::vector<uint32_t> pixels(static_cast<size_t>(width) * height, 0U);
  const auto setPixel = [&](int x, int y, uint32_t color) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
      pixels[static_cast<size_t>(y) * width + x] = color;
    }
  };
  const int left = width * 24 / 800;
  const int right = width * 776 / 800;
  const int top = height * 36 / 600;
  const int bottom = height * 576 / 600;
  for (int x = left; x <= right; ++x) {
    setPixel(x, top, RGB(55, 74, 96));
    setPixel(x, bottom, RGB(55, 74, 96));
  }
  for (int y = top; y <= bottom; ++y) {
    setPixel(left, y, RGB(55, 74, 96));
    setPixel(right, y, RGB(55, 74, 96));
  }

  for (const PointParticle &particle : g_particles) {
    const int x = static_cast<int>(particle.x * width / 800.0F);
    const int y = static_cast<int>(particle.y * height / 600.0F);
    setPixel(x, y, RGB(80, 190, 255));
    setPixel(x + 1, y, RGB(80, 190, 255));
    setPixel(x, y + 1, RGB(80, 190, 255));
  }

  BITMAPINFO bitmapInfo{};
  bitmapInfo.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bitmapInfo.bmiHeader.biWidth = width;
  bitmapInfo.bmiHeader.biHeight = -height;
  bitmapInfo.bmiHeader.biPlanes = 1;
  bitmapInfo.bmiHeader.biBitCount = 32;
  bitmapInfo.bmiHeader.biCompression = BI_RGB;
  SetDIBitsToDevice(dc, 0, 0, width, height, 0, 0, 0, height,
                    pixels.data(), &bitmapInfo, DIB_RGB_COLORS);
  EndPaint(window, &paint);
}

// Updates the point cloud at roughly 60 Hz and reports the measured frame rate.
LRESULT CALLBACK windowProcedure(HWND window, UINT message, WPARAM wParam,
                                 LPARAM lParam) {
  switch (message) {
  case WM_CREATE:
    g_lastFrame = std::chrono::steady_clock::now();
    g_fpsStart = g_lastFrame;
    SetTimer(window, kSimulationTimer, 16, nullptr);
    return 0;
  case WM_TIMER:
    if (wParam == kSimulationTimer) {
      const auto now = std::chrono::steady_clock::now();
      const float dt = std::clamp(
          std::chrono::duration<float>(now - g_lastFrame).count(), 0.0F,
          0.05F);
      g_lastFrame = now;
      updateParticles(dt);
      ++g_frames;

      const float elapsed =
          std::chrono::duration<float>(now - g_fpsStart).count();
      if (elapsed >= 1.0F) {
        const float fps = static_cast<float>(g_frames) / elapsed;
        const std::wstring title = L"CG Particle Preview | " +
                                   std::to_wstring(g_particles.size()) +
                                   L" points | " + std::to_wstring(fps) +
                                   L" FPS (mock CPU simulation)";
        SetWindowTextW(window, title.c_str());
        g_frames = 0;
        g_fpsStart = now;
      }
      InvalidateRect(window, nullptr, FALSE);
    }
    return 0;
  case WM_ERASEBKGND:
    return 1;
  case WM_PAINT:
    paintFrame(window);
    return 0;
  case WM_DESTROY:
    KillTimer(window, kSimulationTimer);
    PostQuitMessage(0);
    return 0;
  default:
    return DefWindowProcW(window, message, wParam, lParam);
  }
}

// Creates a repeatable sample cloud for the first visual integration milestone.
void initializeParticles(size_t count) {
  std::mt19937 random(2110479U);
  std::uniform_real_distribution<float> xPosition(80.0F, 720.0F);
  std::uniform_real_distribution<float> yPosition(64.0F, 250.0F);
  std::uniform_real_distribution<float> horizontalSpeed(-75.0F, 75.0F);
  std::uniform_real_distribution<float> verticalSpeed(-20.0F, 30.0F);

  g_particles.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    g_particles.push_back({xPosition(random), yPosition(random),
                           horizontalSpeed(random), verticalSpeed(random)});
  }
}

} // namespace

int main(int argc, char **argv) {
  size_t particleCount = 50000;
  if (argc > 1) {
    try {
      particleCount = std::stoull(argv[1]);
    } catch (...) {
      MessageBoxW(nullptr, L"Usage: cg_particle_preview [particle-count]",
                  L"Invalid argument", MB_ICONERROR | MB_OK);
      return 2;
    }
  }
  if (particleCount == 0 || particleCount > 500000) {
    MessageBoxW(nullptr, L"Particle count must be between 1 and 500000.",
                L"Invalid argument", MB_ICONERROR | MB_OK);
    return 2;
  }
  initializeParticles(particleCount);

  HINSTANCE instance = GetModuleHandleW(nullptr);
  WNDCLASSW windowClass{};
  windowClass.lpfnWndProc = windowProcedure;
  windowClass.hInstance = instance;
  windowClass.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
  windowClass.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
  windowClass.lpszClassName = kWindowClass;
  if (RegisterClassW(&windowClass) == 0) {
    MessageBoxW(nullptr, L"Could not register the preview window.",
                L"Particle Preview", MB_ICONERROR | MB_OK);
    return 1;
  }

  HWND window = CreateWindowExW(0, kWindowClass, L"CG Particle Preview",
                               WS_OVERLAPPEDWINDOW, CW_USEDEFAULT,
                               CW_USEDEFAULT, 820, 650, nullptr, nullptr,
                               instance, nullptr);
  if (window == nullptr) {
    MessageBoxW(nullptr, L"Could not create the preview window.",
                L"Particle Preview", MB_ICONERROR | MB_OK);
    return 1;
  }

  ShowWindow(window, SW_SHOWDEFAULT);
  UpdateWindow(window);
  MSG message{};
  while (GetMessageW(&message, nullptr, 0, 0) > 0) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  return static_cast<int>(message.wParam);
}
