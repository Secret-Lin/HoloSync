// Minimal NatNet SDK client that emits frame data as JSON Lines.
// The SDK's SecondsSinceHostTimestamp performs Motive/client clock
// synchronization (Cristian's algorithm) and gives frame age at this client.

#include <NatNetClient.h>
#include <NatNetCAPI.h>
#include <windows.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

namespace {
std::atomic<bool> g_running{true};
std::mutex g_output_mutex;
NatNetClient* g_client = nullptr;
double g_local_qpc_frequency = 0.0;
uint64_t g_motive_tick_frequency = 0;
void write_json_number(double value);

BOOL WINAPI console_handler(DWORD signal) {
    if (signal == CTRL_C_EVENT || signal == CTRL_BREAK_EVENT || signal == CTRL_CLOSE_EVENT) {
        g_running.store(false);
        return TRUE;
    }
    return FALSE;
}

void NATNET_CALLCONV log_handler(Verbosity, const char* message) {
    if (message) {
        std::lock_guard<std::mutex> lock(g_output_mutex);
        std::cerr << "NatNet: " << message << std::endl;
    }
}

void NATNET_CALLCONV frame_handler(sFrameOfMocapData* frame, void* user_data) {
    if (!frame || !user_data) return;
    auto* client = static_cast<NatNetClient*>(user_data);

    uint64_t source_ticks = 0;
    const char* time_source = "clock_sync_unavailable";
    bool timestamp_synced = false;
    if (frame->CameraMidExposureTimestamp != 0) {
        source_ticks = frame->CameraMidExposureTimestamp;
        time_source = "camera_mid_exposure";
    } else if (frame->TransmitTimestamp != 0) {
        source_ticks = frame->TransmitTimestamp;
        time_source = "transmit";
    } else if (frame->CameraDataReceivedTimestamp != 0) {
        source_ticks = frame->CameraDataReceivedTimestamp;
        time_source = "camera_data_received";
    }

    double age_seconds = std::numeric_limits<double>::quiet_NaN();
    double capture_host_time = std::numeric_limits<double>::quiet_NaN();
    if (source_ticks != 0) {
        age_seconds = client->SecondsSinceHostTimestamp(source_ticks);
        if (std::isfinite(age_seconds) && age_seconds >= 0.0 && age_seconds < 30.0) {
            timestamp_synced = true;
        } else {
            age_seconds = std::numeric_limits<double>::quiet_NaN();
            time_source = "clock_sync_unavailable";
        }
    }

    LARGE_INTEGER qpc_now{};
    if (!QueryPerformanceCounter(&qpc_now) || g_local_qpc_frequency <= 0.0) return;
    const double host_receive_time = static_cast<double>(qpc_now.QuadPart) / g_local_qpc_frequency;
    if (timestamp_synced) capture_host_time = host_receive_time - age_seconds;

    std::lock_guard<std::mutex> lock(g_output_mutex);
    std::cout << std::setprecision(17)
              << "{\"type\":\"frame\",\"frame_number\":" << frame->iFrame
              << ",\"host_receive_time\":" << host_receive_time
              << ",\"capture_host_time\":";
    if (std::isfinite(capture_host_time)) std::cout << capture_host_time;
    else std::cout << "null";
    std::cout << ",\"capture_time_source\":\"" << time_source << "\""
              << ",\"natnet_timestamp\":";
    write_json_number(frame->fTimestamp);
    std::cout << ",\"camera_mid_exposure_ticks\":" << frame->CameraMidExposureTimestamp
              << ",\"camera_data_received_ticks\":" << frame->CameraDataReceivedTimestamp
              << ",\"transmit_ticks\":" << frame->TransmitTimestamp
              << ",\"motive_timestamp_age_seconds\":";
    if (std::isfinite(age_seconds)) std::cout << age_seconds;
    else std::cout << "null";
    std::cout << ",\"motive_tick_frequency\":" << g_motive_tick_frequency
              << ",\"motive_timecode\":" << frame->Timecode
              << ",\"motive_timecode_subframe\":" << frame->TimecodeSubframe
              << ",\"rigid_bodies\":{";

    for (int i = 0; i < frame->nRigidBodies; ++i) {
        const auto& body = frame->RigidBodies[i];
        const bool body_valid = (body.params & 0x01) && std::isfinite(body.x) && std::isfinite(body.y) &&
            std::isfinite(body.z) && std::isfinite(body.qx) && std::isfinite(body.qy) &&
            std::isfinite(body.qz) && std::isfinite(body.qw);
        if (i) std::cout << ',';
        std::cout << '"' << body.ID << "\":{\"position_raw\":[";
        write_json_number(body.x); std::cout << ',';
        write_json_number(body.y); std::cout << ',';
        write_json_number(body.z); std::cout << "],\"rotation_xyzw\":[";
        write_json_number(body.qx); std::cout << ',';
        write_json_number(body.qy); std::cout << ',';
        write_json_number(body.qz); std::cout << ',';
        write_json_number(body.qw);
        std::cout << "],\"tracking_valid\":" << (body_valid ? "true" : "false")
                  << ",\"marker_error\":";
        write_json_number(body.MeanError);
        std::cout << '}';
    }
    std::cout << "}}" << std::endl;
}

std::string version_string(const uint8_t version[4]) {
    return std::to_string(version[0]) + "." + std::to_string(version[1]) + "." +
           std::to_string(version[2]) + "." + std::to_string(version[3]);
}

void write_json_number(double value) {
    if (std::isfinite(value)) std::cout << value;
    else std::cout << "null";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: natnet_clock_bridge.exe <server-ip> <client-ip> <multicast|unicast>\n";
        return 2;
    }

    LARGE_INTEGER qpc_frequency{};
    if (!QueryPerformanceFrequency(&qpc_frequency) || qpc_frequency.QuadPart <= 0) {
        std::cerr << "QueryPerformanceFrequency failed\n";
        return 3;
    }
    g_local_qpc_frequency = static_cast<double>(qpc_frequency.QuadPart);
    SetConsoleCtrlHandler(console_handler, TRUE);
    NatNet_SetLogCallback(log_handler);

    NatNetClient client;
    g_client = &client;
    sNatNetClientConnectParams params;
    params.connectionType = (std::string(argv[3]) == "unicast")
        ? ConnectionType_Unicast : ConnectionType_Multicast;
    params.serverAddress = argv[1];
    params.localAddress = argv[2];

    const ErrorCode connect_result = client.Connect(params);
    if (connect_result != ErrorCode_OK) {
        std::cerr << "NatNet Connect failed with error code " << static_cast<int>(connect_result) << std::endl;
        return 4;
    }

    sServerDescription server{};
    const ErrorCode description_result = client.GetServerDescription(&server);
    if (description_result != ErrorCode_OK || !server.HostPresent || server.HighResClockFrequency == 0) {
        std::cerr << "NatNet server description is missing or does not expose a high-resolution clock; "
                  << "NatNet 3.0+ is required for timestamped Motive data.\n";
        client.Disconnect();
        return 5;
    }
    g_motive_tick_frequency = server.HighResClockFrequency;
    client.SetFrameReceivedCallback(frame_handler, &client);

    unsigned char sdk_version[4]{};
    NatNet_GetVersion(sdk_version);
    {
        std::lock_guard<std::mutex> lock(g_output_mutex);
        std::cout << "{\"type\":\"status\",\"status\":\"connected\",\"server_app\":\""
                  << server.szHostApp << "\",\"server_version\":\""
                  << version_string(server.HostAppVersion) << "\",\"natnet_version\":\""
                  << version_string(server.NatNetVersion) << "\",\"natnet_sdk_version\":\""
                  << version_string(sdk_version) << "\",\"motive_tick_frequency\":"
                  << g_motive_tick_frequency << ",\"local_qpc_frequency\":"
                  << std::setprecision(17) << g_local_qpc_frequency
                  << ",\"clock_sync_method\":\"NatNet SDK SecondsSinceHostTimestamp (Cristian)\"}"
                  << std::endl;
    }

    while (g_running.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    client.Disconnect();
    g_client = nullptr;
    return 0;
}
