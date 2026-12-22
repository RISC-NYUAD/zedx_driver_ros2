#include "zed_launcher/zed_body_fusion_node.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <exception>
#include <memory>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

#include <rclcpp/rclcpp.hpp>

namespace {

std::atomic_bool g_stop_requested{false};
volatile sig_atomic_t g_signal_pipe_write_fd = -1;

void wakeSignalPipe() {
  const int fd = static_cast<int>(g_signal_pipe_write_fd);
  if (fd >= 0) {
    const char byte = 1;
    const ssize_t ignored = ::write(fd, &byte, 1);
    (void)ignored;
  }
}

void handleStopSignal(int /*signum*/) {
  g_stop_requested.store(true, std::memory_order_relaxed);
  wakeSignalPipe();
}

void setSignalHandlers(void (*handler)(int)) {
  struct sigaction action {};
  action.sa_handler = handler;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
}

} // namespace

int main(int argc, char **argv) {
  int signal_pipe[2] = {-1, -1};
  if (::pipe(signal_pipe) == 0) {
    ::fcntl(signal_pipe[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(signal_pipe[1], F_SETFD, FD_CLOEXEC);
    const int write_flags = ::fcntl(signal_pipe[1], F_GETFL, 0);
    if (write_flags >= 0) {
      ::fcntl(signal_pipe[1], F_SETFL, write_flags | O_NONBLOCK);
    }
    g_signal_pipe_write_fd = signal_pipe[1];
  }

  setSignalHandlers(handleStopSignal);
  // Handle SIGINT/SIGTERM directly so camera workers, Fusion, streams, and ROS
  // publishers shut down cleanly BEFORE rclcpp::shutdown() closes the RMW
  // session (preventing rmw_zenoh_cpp publish-during-close hangs and leaving
  // stale receivers on the streaming server).
  rclcpp::init(argc, argv, rclcpp::InitOptions(),
               rclcpp::SignalHandlerOptions::None);

  int exit_code = 0;
  {
    rclcpp::executors::SingleThreadedExecutor executor;
    std::thread signal_watcher;
    if (signal_pipe[0] >= 0) {
      signal_watcher = std::thread([read_fd = signal_pipe[0], &executor]() {
        char buf[16];
        for (;;) {
          const ssize_t n = ::read(read_fd, buf, sizeof(buf));
          if (n > 0) {
            executor.cancel();
            break;
          }
          if (n == 0) {
            break;
          }
          if (errno != EINTR) {
            break;
          }
        }
      });
    }

    try {
      auto node = std::make_shared<zed_launcher::ZedBodyFusionNode>(
          rclcpp::NodeOptions(), "/zed_fusion", &g_stop_requested,
          []() { wakeSignalPipe(); });

      if (!g_stop_requested.load(std::memory_order_relaxed) &&
          !node->fatalStopTriggered()) {
        executor.add_node(node);
        while (!g_stop_requested.load(std::memory_order_relaxed) &&
               !node->fatalStopTriggered() && rclcpp::ok()) {
          executor.spin_once(std::chrono::milliseconds(100));
        }
        executor.remove_node(node);
      }

      if (node->fatalStopTriggered()) {
        exit_code = 1;
      }

      node->shutdown();
      node.reset();
    } catch (const std::exception &error) {
      RCLCPP_FATAL(rclcpp::get_logger("body_tracking_node"), "%s",
                   error.what());
      exit_code = 1;
    }

    wakeSignalPipe();
    if (signal_watcher.joinable()) {
      signal_watcher.join();
    }
  }

  setSignalHandlers(SIG_DFL);
  g_signal_pipe_write_fd = -1;
  if (signal_pipe[0] >= 0) {
    ::close(signal_pipe[0]);
  }
  if (signal_pipe[1] >= 0) {
    ::close(signal_pipe[1]);
  }

  rclcpp::shutdown();
  return exit_code;
}
