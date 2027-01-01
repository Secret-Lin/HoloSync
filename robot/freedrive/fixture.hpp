#pragma once
#include <flexiv/Data.hpp>
#include <limits>
struct Device {
    std::string scenario;
    bool operational, running = false;
    flexiv::Mode mode = flexiv::IDLE;
    Clock::time_point start;
    explicit Device(std::string s) : scenario(s), operational(s != "disabled") {}
    bool later() const { return running && Clock::now() - start > 160ms; }
    bool isConnected() const { return !(later() && scenario == "drop"); }
    bool isFault() const { return later() && scenario == "fault"; }
    bool isRecoveryState() const { return false; }
    bool isEstopReleased() const { return true; }
    bool isOperational() const { return operational; }
    bool isStopped() const { return !running; }
    bool isBusy() const {
        return scenario == "busy" || (running && !(later() && scenario == "ended"));
    }
    flexiv::Mode getMode() const { return mode; }
    flexiv::RobotInfo info() const {
        flexiv::RobotInfo result;
        result.serialNum = "Rizon 4-EXAMPLE";
        result.DOF = 7;
        return result;
    }
    std::vector<std::string> getPlanNameList() const {
        return {scenario == "missing" ? "other" : plan};
    }
    int planChecks = 0;
    void getPlanInfo(flexiv::PlanInfo& info) {
        ++planChecks;
        if (planChecks > 1 && scenario == "slow-plan") std::this_thread::sleep_for(320ms);
        info.assignedPlanName = planChecks > 1 && scenario == "switched-plan" ? "other" : plan;
    }
    void writeDigitalOutput(unsigned port, bool high) {
        std::cout << "MOCK writeDigitalOutput " << port << ' ' << int(high) << std::endl;
        if (scenario == "io-failure" || (scenario == "valve-failure" && port != 1))
            throw std::runtime_error("Simulated IO error");
    }
    void getRobotStates(flexiv::RobotStates& state) const {
        require(running, "Unexpected state read before activation");
        // Deliberately different TCP and flange to catch accidental tool dependence.
        state.tcpPose = {0.02, 0.03, 0.04, 1, 0, 0, 0};
        auto& p = state.flangePose;
        p = {0.42, -0.13, 0.56, 0.8, 0.0, 0.6, 0.0};
        if (scenario == "identity") p = {0, 0, 0, -1, 0, 0, 0};
        if (scenario == "bad-size") p.resize(6);
        if (scenario == "bad-quaternion") p[3] = 0;
        if (scenario == "nan") p[1] = std::numeric_limits<double>::quiet_NaN();
        if (scenario == "read-failure") throw std::runtime_error("Simulated read failure");
    }
    void setMode(flexiv::Mode m) { std::cout << "MOCK setMode\n"; mode = m; }
    void enable() { std::cout << "MOCK enable\n"; operational = true; }
    void executePlan(const std::string& name) {
        require(name == plan, "Wrong plan");
        std::cout << "MOCK executePlan\n"; start = Clock::now(); running = true;
    }
    void stop() {
        std::cout << "MOCK stop\n";
        require(scenario != "stop-fails", "Simulated stop failure");
        running = false; mode = flexiv::IDLE;
    }
};
