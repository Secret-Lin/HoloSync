#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include <flexiv/Mode.hpp>

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
constexpr auto plan = "PLAN-FreeDriveAuto";
static volatile std::sig_atomic_t interrupted = 0;
static void cancel(int) { interrupted = 1; }
struct StopRequested {};
static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

#ifdef OFFLINE_FIXTURE
#include "fixture.hpp"
#else
#include <flexiv/Robot.hpp>
using Device = flexiv::Robot;
#endif

enum class IoMode { Disabled, Grip, Standalone };
enum class Supply { NotRequested, Acknowledged, Unconfirmed };
struct OutputRequest {
    int seq = 0;
    unsigned port = 0;
    bool high = false;
    Clock::time_point expires;
};

// The next request is sent only after consuming the previous reply. A stream of
// delayed heartbeats cannot keep this session alive indefinitely.
class Channel {
    std::string pending;
    int sequence = 0;
public:
    bool exchange(bool waiting = false, OutputRequest* request = nullptr) {
        if (interrupted) throw StopRequested{};
        const auto id = std::to_string(++sequence);
        const auto sent = Clock::now();
        std::cout << "FD PING " << id << std::endl;
        const auto deadline = Clock::now() + 1500ms;
        while (Clock::now() < deadline) {
            if (interrupted) throw StopRequested{};
            pollfd fd{STDIN_FILENO, POLLIN, 0};
            int n = poll(&fd, 1, 30);
            if (interrupted) throw StopRequested{};
            if (!n) continue;
            require(n > 0 && (fd.revents & POLLIN), "Host channel closed");
            char buf[96];
            auto count = read(STDIN_FILENO, buf, sizeof(buf));
            require(count > 0, "Host EOF");
            pending.append(buf, count);
            require(pending.size() < 128, "Invalid host frame");
            if (pending.find('\n') == std::string::npos) continue;
            auto line = pending;
            pending.clear();
            if (line == "STOP\n" || line.find("\nSTOP\n") != std::string::npos)
                throw StopRequested{};
            if (waiting && line == "START " + id + "\n") return true;
            if (line.rfind("DO", 0) == 0 || line.rfind("AUX", 0) == 0) {
                if (!request) {
                    std::cout << "FD IO_REJECTED " << id << " not_active_or_disallowed" << std::endl;
                } else if (line == "DO9 " + id + " 1\n" || line == "DO9 " + id + " 0\n") {
                    *request = {sequence, 9, line == "DO9 " + id + " 1\n", sent + 300ms};
                } else if (line == "DO8 " + id + " 1\n" || line == "DO8 " + id + " 0\n") {
                    *request = {sequence, 8, line == "DO8 " + id + " 1\n", sent + 300ms};
                } else if (line == "AUX1 " + id + " 1\n") {
                    *request = {sequence, 1, true, sent + 300ms};
                } else {
                    std::cout << "FD IO_REJECTED " << id << " invalid_or_stale" << std::endl;
                }
                return false;
            }
            require(line == "PONG " + id + "\n", "Invalid heartbeat");
            return false;
        }
        throw std::runtime_error("Heartbeat timeout");
    }
};

static void check(Device& r) {
    require(r.isConnected(), "Lost RDK connection");
    require(!r.isFault() && !r.isRecoveryState() && r.isEstopReleased(),
            "Fault, recovery or emergency stop");
}
static bool idle(Device& r) {
    return r.isConnected() && !r.isBusy() && r.getMode() == flexiv::IDLE && r.isStopped();
}
// Commands are consumed only by the matching heartbeat. Never queue or retry
// an output, including after a write whose result is unknown.
static void writeRequested(Device& r, const OutputRequest& cmd, IoMode mode, Clock::time_point end,
                           Supply& supply) {
    if (!cmd.seq) return;
    auto reject = [&](const char* reason) {
        std::cout << "FD IO_REJECTED " << cmd.seq << ' ' << reason << std::endl;
    };
    if (Clock::now() >= cmd.expires || Clock::now() >= end) return reject("expired");
    if (supply == Supply::Unconfirmed) return reject("previous_write_unconfirmed");
    if (cmd.port == 1) {
        if (!cmd.high || supply != Supply::NotRequested) return reject("aux1_already_requested");
    } else if (cmd.port == 8 || cmd.port == 9) {
        if (supply != Supply::Acknowledged) return reject("aux1_required");
    } else return reject("disallowed_output");
    try {
        if (mode == IoMode::Grip) {
            flexiv::PlanInfo current;
            r.getPlanInfo(current);
            if (current.assignedPlanName != plan || !r.isBusy() || !r.isOperational() ||
                r.getMode() != flexiv::NRT_PLAN_EXECUTION) return reject("wrong_plan_state");
        } else if (mode != IoMode::Standalone || !idle(r)) return reject("not_idle");
        check(r);
    } catch (...) {
        return reject("state_unavailable");
    }
    // A STOP, EOF or signal may have arrived during the blocking plan query.
    pollfd fd{STDIN_FILENO, POLLIN, 0};
    if (interrupted || poll(&fd, 1, 0) != 0) return reject("cancelled");
    if (Clock::now() >= cmd.expires || Clock::now() >= end) return reject("expired");
    bool ack = false;
    try {
        r.writeDigitalOutput(cmd.port, cmd.high);
        ack = r.isConnected();
    } catch (...) {
        // The controller may have acted before a response was lost.
    }
    std::cout << (ack ? "FD IO_ACK " : "FD IO_UNCONFIRMED ") << cmd.seq
              << ' ' << cmd.port << ' ' << int(cmd.high) << std::endl;
    // An RDK return is not electrical readback. Never replay an ambiguous write.
    if (!ack || !std::cout) supply = Supply::Unconfirmed;
    else if (cmd.port == 1) supply = Supply::Acknowledged;
}
static void awaitStart(Channel& host) {
    std::cout << "FD READY" << std::endl;
    auto wait_until = Clock::now() + 60s;
    while (!host.exchange(true)) {
        require(Clock::now() < wait_until, "Start confirmation expired");
        std::this_thread::sleep_for(80ms);
    }
}
// Standalone IO does not own any arm task: never enable, change mode or stop.
static int ioSession(Device& r) {
    Channel host;
    bool active = false;
    int result = 0;
    try {
        const auto info = r.info();
        require(info.serialNum == "Rizon 4-EXAMPLE" && info.DOF == 7, "Unexpected robot identity");
        check(r);
        require(idle(r), "IO requires stopped, idle robot with no other task");
        std::cout << "serial=" << info.serialNum << " IO_ONLY" << std::endl;
        awaitStart(host);
        check(r);
        require(idle(r), "Robot no longer idle");
        active = true;
        std::cout << "FD ACTIVE" << std::endl;
        const auto end = Clock::now() + 120s;
        Supply supply = Supply::NotRequested;
        while (Clock::now() < end) {
            OutputRequest cmd;
            host.exchange(false, &cmd);
            writeRequested(r, cmd, IoMode::Standalone, end, supply);
            check(r);
            require(idle(r), "Robot no longer idle");
            std::this_thread::sleep_for(60ms);
        }
        std::cout << "FD SESSION_LIMIT" << std::endl;
    } catch (const StopRequested&) {
    } catch (const std::exception& e) {
        std::cerr << "FD ERROR " << e.what() << std::endl;
        result = 2;
    } catch (...) { result = 2; }
    std::cout << (active ? "FD IO_EXIT" : "FD NOT_STARTED") << std::endl;
    return result;
}
static void publishFlange(Device& r, unsigned seq) {
    // Read the measured physical flange, unaffected by the selected tool/TCP.
    // This is guest read time, not a sample timestamp in the Motive clock.
    flexiv::RobotStates state;
    r.getRobotStates(state);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
    const auto& p = state.flangePose;  // RDK 0.8: metres, qw qx qy qz
    if (p.size() != 7 || !std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); })) {
        std::cout << "FD INVALID_FLANGE" << std::endl;
        return;
    }
    const double qnorm = std::hypot(p[3], std::hypot(p[4], p[5], p[6]));
    const bool identity = std::hypot(p[0], p[1], p[2]) < 1e-8 && std::hypot(p[4], p[5], p[6]) < 1e-8;
    if (identity || std::abs(qnorm - 1.0) > 1e-3) {
        std::cout << "FD INVALID_FLANGE" << std::endl;
        return;
    }
    std::cout << "FD FLANGE " << seq << ' ' << ns << std::setprecision(16)
              << ' ' << p[0] << ' ' << p[1] << ' ' << p[2]
              << ' ' << p[4]/qnorm << ' ' << p[5]/qnorm << ' ' << p[6]/qnorm
              << ' ' << p[3]/qnorm << std::endl;
}
static bool finish(Device& r) {
    // Do not let loss of the reporting pipe prevent stop or local confirmation.
    try {
        if (!r.isConnected()) return false;
        r.stop();
        auto deadline = Clock::now() + 5s;
        int good = 0;
        while (Clock::now() < deadline) {
            std::this_thread::sleep_for(50ms);
            if (!r.isConnected()) return false;
            good = idle(r) ? good+1 : 0;
            if (good >= 4) return true;
        }
    } catch (const std::exception& e) { std::cerr << e.what() << std::endl; }
    catch (...) {}
    return false;
}
static int session(Device& r, bool allow_enable, bool calibrate, IoMode io) {
    Channel host;
    bool owned = false;
    int result = 0;
    try {
        const auto info = r.info();
        require(info.serialNum == "Rizon 4-EXAMPLE" && info.DOF == 7, "Unexpected robot identity");
        check(r);
        const auto plans = r.getPlanNameList();
        std::cout << "serial=" << info.serialNum << " operational=" << std::boolalpha
                  << r.isOperational() << " idle_mode=" << (r.getMode() == flexiv::IDLE)
                  << " busy=" << r.isBusy() << " stopped=" << r.isStopped()
                  << " PLAN-FreeDriveAuto_available="
                  << (std::count(plans.begin(), plans.end(), plan) == 1) << std::endl;
        require(std::count(plans.begin(), plans.end(), plan) == 1, "Missing or ambiguous FreeDrive plan");
        require(idle(r), "Requires stopped, idle robot with no other task");
        require(r.isOperational() || allow_enable, "Not operational. No permission to enable");
        awaitStart(host);
        check(r);
        require(idle(r), "Robot no longer idle");
        if (!r.isOperational()) {
            require(allow_enable, "Enable not authorized");
            host.exchange();
            check(r);
            require(idle(r), "Robot state changed");
            owned = true;
            r.enable();
            auto ready_by = Clock::now() + 15s;
            do {
                host.exchange();
                check(r);
                require(Clock::now() < ready_by, "Enable timeout. Check local controller");
                std::this_thread::sleep_for(50ms);
            } while (!r.isOperational());
        }
        host.exchange();
        check(r);
        require(idle(r) && r.isOperational(), "Not stopped and operational");
        owned = true;
        r.setMode(flexiv::NRT_PLAN_EXECUTION);
        host.exchange();
        check(r);
        require(r.isOperational() && r.isStopped() && !r.isBusy()
                && r.getMode() == flexiv::NRT_PLAN_EXECUTION, "Plan mode unavailable");
        r.executePlan(plan);
        auto started = Clock::now();
        bool active = false;
        unsigned seq = 0;
        Supply supply = Supply::NotRequested;
        while (true) {
            OutputRequest cmd;
            host.exchange(false, active && io == IoMode::Grip ? &cmd : nullptr);
            writeRequested(r, cmd, io, started + 120s, supply);
            check(r);
            require(r.isOperational() && r.getMode() == flexiv::NRT_PLAN_EXECUTION,
                    "Operational state or mode changed");
            if (!active) {
                require(Clock::now() - started < 2s, "No active plan confirmation");
                if (r.isBusy()) {
                    flexiv::PlanInfo current;
                    r.getPlanInfo(current);
                    require(current.assignedPlanName == plan, "Unexpected active plan");
                    host.exchange();
                    check(r);
                    require(r.isBusy() && r.isOperational(), "Plan ended during startup");
                    active = true;
                    std::cout << "FD ACTIVE" << std::endl;
                }
            } else if (!r.isBusy()) {
                std::cout << "FD PLAN_ENDED" << std::endl;
                break;
            }
            if (Clock::now() - started >= 120s) {
                std::cout << "FD SESSION_LIMIT" << std::endl;
                break;
            }
            if (active && calibrate) publishFlange(r, ++seq);
            std::this_thread::sleep_for(60ms);
        }
    } catch (const StopRequested&) {
        // Unwind here for Enter, Ctrl+C and local signals.
    } catch (const std::exception& e) {
        std::cerr << "FD ERROR " << e.what() << std::endl;
        result = 2;
    } catch (...) { result = 2; }
    if (!owned) { std::cout << "FD NOT_STARTED" << std::endl; return result; }
    bool confirmed = finish(r);
    std::cout << (confirmed ? "FD STOP_CONFIRMED" : "FD STOP_UNCONFIRMED") << std::endl;
    return confirmed ? result : 3;
}
int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    for (int sig : {SIGINT, SIGTERM, SIGHUP}) std::signal(sig, cancel);
    try {
        int next = 2;
        IoMode io = IoMode::Disabled;
        if (next < argc && std::string(argv[next]) == "--grip") io = IoMode::Grip;
        if (next < argc && std::string(argv[next]) == "--io-only") io = IoMode::Standalone;
        if (io != IoMode::Disabled) ++next;
        const bool calibrate = next < argc && std::string(argv[next]) == "--calibrate";
        if (calibrate) ++next;
        const bool enable = next < argc && std::string(argv[next]) == "--enable";
        if (enable) ++next;
        require(argc == next && !(calibrate && io != IoMode::Disabled) &&
                !(enable && io == IoMode::Standalone), "Invalid arguments");
#ifdef OFFLINE_FIXTURE
        Device robot(argv[1]);
#else
        std::string ip(argv[1]);
        require(ip.rfind("198.51.100.", 0) == 0 && ip != "198.51.100.100", "Wrong local IP");
        Device robot("198.51.100.100", ip);
#endif
        if (io == IoMode::Standalone) return ioSession(robot);
        return session(robot, enable, calibrate, io);
    } catch (const std::exception& e) {
        std::cerr << "FD ERROR " << e.what() << std::endl;
        return 2;
    }
}
