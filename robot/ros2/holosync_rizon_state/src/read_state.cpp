#include <arpa/inet.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <flexiv/Robot.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>

namespace {
constexpr char usage[] =
    "read_state (--fixture | --connect --robot-ip IPv4 --local-ip IPv4) "
    "[--once | --samples 1..600] [--inspect] [--tcp-pairs]\n";

struct Options {
    bool fixture = false;
    bool inspect = false;
    bool tcp_pairs = false;
    std::string robot_ip;
    std::string local_ip;
    unsigned int samples = 1;
};

Options parse_options(int argc, char** argv)
{
    Options options;
    bool connect = false;
    bool count_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--fixture" && !options.fixture) {
            options.fixture = true;
        } else if (arg == "--inspect" && !options.inspect) {
            options.inspect = true;
        } else if (arg == "--tcp-pairs" && !options.tcp_pairs) {
            options.tcp_pairs = true;
        } else if (arg == "--connect" && !connect) {
            connect = true;
        } else if (arg == "--robot-ip" || arg == "--local-ip") {
            auto& ip = arg == "--robot-ip" ? options.robot_ip : options.local_ip;
            in_addr address{};
            if (!ip.empty() || ++i >= argc || inet_pton(AF_INET, argv[i], &address) != 1 ||
                address.s_addr == 0 || IN_MULTICAST(ntohl(address.s_addr)) || address.s_addr == INADDR_BROADCAST) {
                throw std::invalid_argument("Expected one explicit unicast IPv4 address per interface");
            }
            ip = argv[i];
        } else if (arg == "--once" && !count_set) {
            count_set = true;
        } else if (arg == "--samples" && !count_set && ++i < argc) {
            count_set = true;
            const std::string count = argv[i];
            if (count.empty() || count.size() > 3 || count.find_first_not_of("0123456789") != std::string::npos ||
                std::stoul(count) < 1 || std::stoul(count) > 600) {
                throw std::invalid_argument("--samples must be 1..600");
            }
            options.samples = std::stoul(count);
        } else {
            throw std::invalid_argument("Unexpected, repeated, or incomplete option: " + arg);
        }
    }
    if (connect == options.fixture ||
        (connect && (options.robot_ip.empty() || options.local_ip.empty() || options.local_ip == options.robot_ip)) ||
        (options.fixture && (!options.robot_ip.empty() || !options.local_ip.empty()))) {
        throw std::invalid_argument("Select one source and specify both distinct IPs only for --connect");
    }
    return options;
}

void require_vector(const std::vector<double>& values, size_t size, const char* name)
{
    if (values.size() != size || !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
        throw std::runtime_error(std::string("Invalid or unavailable RDK field: ") + name);
    }
}

void print_vector(const char* name, const std::vector<double>& data)
{
    std::cout << name << "=[";
    for (size_t i = 0; i < data.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << data[i];
    }
    std::cout << "]\n";
}

bool valid_feedback_pose(const std::vector<double>& pose)
{
    if (pose.size() != 7 ||
        !std::all_of(pose.begin(), pose.end(), [](double v) { return std::isfinite(v); })) return false;
    const double distance = std::hypot(pose[0], pose[1], pose[2]);
    const double norm = std::hypot(std::hypot(pose[3], pose[4]), std::hypot(pose[5], pose[6]));
    return distance > 1e-6 && distance < 3.0 && std::abs(norm - 1.0) <= 1e-3;
}

void wait_for_feedback(flexiv::Robot& robot)
{
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + seconds(2);
    unsigned int consecutive = 0;
    while (rclcpp::ok() && steady_clock::now() < deadline) {
        if (!robot.isConnected()) throw std::runtime_error("RDK disconnected during warm-up");
        flexiv::RobotStates warmup;
        robot.getRobotStates(warmup);
        if (valid_feedback_pose(warmup.flangePose) && valid_feedback_pose(warmup.tcpPose)) {
            if (++consecutive == 3 && steady_clock::now() <= deadline) return;
        } else {
            consecutive = 0;
        }
        std::this_thread::sleep_until(std::min(deadline, steady_clock::now() + milliseconds(50)));
    }
    throw std::runtime_error("Flange/TCP feedback not initialized after 2 s; no archive");
}

void read_state(const Options& options)
{
    const std::string prefix = options.fixture ? "/holosync/rizon_fixture" : "/holosync/rizon";
    rclcpp::NodeOptions settings;
    settings.start_parameter_services(false).start_parameter_event_publisher(false);
    auto node = std::make_shared<rclcpp::Node>("holosync_rizon_state", settings);
    auto joints_pub = node->create_publisher<sensor_msgs::msg::JointState>(prefix + "/joint_states", 1);
    auto pose_pub = node->create_publisher<geometry_msgs::msg::PoseStamped>(prefix + "/tcp_pose", 1);
    auto wrench_pub = node->create_publisher<geometry_msgs::msg::WrenchStamped>(prefix + "/external_wrench_tcp", 1);
    auto status_pub = node->create_publisher<std_msgs::msg::String>(prefix + "/status", 1);

    std::unique_ptr<flexiv::Robot> robot;
    flexiv::RobotInfo info;
    flexiv::RobotStates state;
    if (options.fixture) {
        info.serialNum = "OFFLINE_FIXTURE";
        info.softwareVer = "fixture";
        info.DOF = 7;
        state.q = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7};
        state.dq.assign(7, 0.0);
        state.tau.assign(7, 0.0);
        state.tcpPose = {0.123, -0.456, 0.789, 0.8, 0.0, 0.6, 0.0};
        state.flangePose = {0.219, -0.456, 0.761, 0.8, 0.0, -0.6, 0.0};
        state.extWrenchInTcp = {1, 2, 3, 0.1, 0.2, 0.3};
    } else {
        robot = std::make_unique<flexiv::Robot>(options.robot_ip, options.local_ip);
        if (!robot->isConnected()) throw std::runtime_error("RDK connection unavailable");
        info = robot->info();
        if (options.tcp_pairs) wait_for_feedback(*robot);
    }

    std::cout << std::boolalpha << std::setprecision(10);
    if (options.inspect && robot) {
        const auto plans = robot->getPlanNameList();
        std::cout << "PLAN-FreeDriveAuto_available="
                  << (std::count(plans.begin(), plans.end(), "PLAN-FreeDriveAuto") == 1)
                  << " idle_mode=" << (robot->getMode() == flexiv::Mode::IDLE)
                  << " stopped=" << robot->isStopped() << " recovery=" << robot->isRecoveryState()
                  << std::endl;
    }
    for (unsigned int i = 0; i < options.samples && rclcpp::ok(); ++i) {
        std::ostringstream summary;
        summary << "source=" << (options.fixture ? "fixture" : "rdk")
                << " serial=" << info.serialNum << " software=" << info.softwareVer
                << " dof=" << info.DOF << " sample=" << i + 1;
        if (robot) {
            if (!robot->isConnected()) throw std::runtime_error("RDK disconnected");
            summary << std::boolalpha << " connected=true fault=" << robot->isFault()
                    << " operational=" << robot->isOperational() << " busy=" << robot->isBusy()
                    << " estop_released=" << robot->isEstopReleased();
        }
        if (info.DOF != 7) throw std::runtime_error("Expected a seven-axis robot");
        if (robot) robot->getRobotStates(state);
        // RDK 0.8 reports no acquisition clock. Stamp the guest-side read only.
        const auto read_time = node->now();
        require_vector(state.q, info.DOF, "q");
        require_vector(state.dq, info.DOF, "dq");
        require_vector(state.tau, info.DOF, "tau");
        require_vector(state.tcpPose, 7, "tcpPose");
        require_vector(state.extWrenchInTcp, 6, "extWrenchInTcp");
        const auto& p = state.tcpPose;
        const double norm = std::sqrt(p[3]*p[3] + p[4]*p[4] + p[5]*p[5] + p[6]*p[6]);
        if (std::abs(norm - 1.0) > 1e-3) throw std::runtime_error("Invalid RDK TCP quaternion");
        // Some controllers return identity before TCP feedback is ready. Never feed it to calibration.
        const bool placeholder = std::hypot(p[0], p[1], p[2]) < 1e-8 &&
                                 std::hypot(p[4], p[5], p[6]) < 1e-8;
        summary << " tcp_identity=" << std::boolalpha << placeholder;
        std_msgs::msg::String status;
        status.data = summary.str();
        std::cout << status.data << std::endl;
        status_pub->publish(status);
        if (options.tcp_pairs) {
            // These two measured poses come from the same getRobotStates call.
            // Keep them on one line even when the SDK writes diagnostic messages.
            const auto& f = state.flangePose;
            if (!valid_feedback_pose(f) || !valid_feedback_pose(p)) {
                throw std::runtime_error("Invalid or uninitialized flange/TCP feedback");
            }
            std::ostringstream pair;
            pair << std::setprecision(17) << "TCP_PAIR " << i + 1 << " " << read_time.nanoseconds();
            for (const auto* pose : {&f, &p}) {
                for (int j : {0, 1, 2, 4, 5, 6, 3}) pair << " " << (*pose)[j];
            }
            std::cout << pair.str() << std::endl;
        }

        sensor_msgs::msg::JointState joints;
        joints.header.stamp = read_time;
        for (unsigned int joint = 1; joint <= info.DOF; ++joint) {
            joints.name.emplace_back("joint" + std::to_string(joint));
        }
        joints.position = state.q;
        joints.velocity = state.dq;
        joints.effort = state.tau;
        geometry_msgs::msg::PoseStamped tcp;
        tcp.header.stamp = read_time;
        tcp.header.frame_id = "rizon_base";
        tcp.pose.position.x = p[0];
        tcp.pose.position.y = p[1];
        tcp.pose.position.z = p[2];
        tcp.pose.orientation.w = p[3];
        tcp.pose.orientation.x = p[4];
        tcp.pose.orientation.y = p[5];
        tcp.pose.orientation.z = p[6];
        geometry_msgs::msg::WrenchStamped wrench;
        wrench.header.stamp = read_time;
        wrench.header.frame_id = "rizon_tcp";
        const auto& w = state.extWrenchInTcp;
        wrench.wrench.force.x = w[0];
        wrench.wrench.force.y = w[1];
        wrench.wrench.force.z = w[2];
        wrench.wrench.torque.x = w[3];
        wrench.wrench.torque.y = w[4];
        wrench.wrench.torque.z = w[5];
        joints_pub->publish(joints);
        if (!placeholder) pose_pub->publish(tcp);
        wrench_pub->publish(wrench);
        std::cout << "guest_read_time_ns=" << read_time.nanoseconds() << '\n';
        print_vector("q_rad", state.q);
        print_vector("dq_rad_s", state.dq);
        print_vector("tau_Nm", state.tau);
        if (placeholder) std::cout << "TCP_IDENTITY: pose withheld; do not use for registration\n";
        else print_vector("tcp_rizon_base_xyz_m_xyzw", {p[0], p[1], p[2], p[4], p[5], p[6], p[3]});
        print_vector("estimated_external_wrench_rizon_tcp_N_Nm", w);
        std::cout << std::flush;
        if (i + 1 < options.samples) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        if (setenv("ROS_LOCALHOST_ONLY", "1", 1) != 0) throw std::runtime_error("Cannot limit DDS to localhost");
        rclcpp::init(0, nullptr);
        read_state(options);
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n' << usage;
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    }
}
