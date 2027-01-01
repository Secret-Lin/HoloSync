// One supervised pick or an explicitly negotiated, bounded three-pick cycle.
// Coordinates in metres in the robot base frame.
// Each command is an explicit response to a single fresh measured state.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <exception>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#include <flexiv/Exception.hpp>
#include <flexiv/Mode.hpp>

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Vec = std::vector<double>;
static volatile std::sig_atomic_t cancelled = 0;
static void cancel(int) { cancelled = 1; }
// Only a complete, standalone reply on the ordinary command channel can
// request an idle handoff. EOF, cancellation and moving-heartbeat stops cannot.
struct Stop { bool standalone = false; };
static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
#ifdef OFFLINE_FIXTURE
#include "fixture.hpp"
#else
#include <flexiv/Robot.hpp>
using Device = flexiv::Robot;
#endif

static double norm(const Vec& a, int at = 0) {
    return std::hypot(a[at], a[at+1], a[at+2]);
}
constexpr double stationTcpBaseRadiusM = 1.000;
static void checkBaseRadius(const Vec& tcp) {
    require(norm(tcp)<=stationTcpBaseRadiusM,"tcp_base_radius");
}
static double distance(const Vec& a, const Vec& b) {
    return std::hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]);
}
static void valid(const Vec& v, size_t size) {
    require(v.size() == size &&
        std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }),
        "invalid_feedback");
}
static void pose(Vec& p) {
    valid(p, 7);
    const double n = std::hypot(p[3], norm(p, 4));
    require(norm(p) > 1e-6 && std::abs(n-1) < .001, "invalid_pose");
    for (int i = 3; i < 7; ++i) p[i] /= n;
}
constexpr double rad = 3.141592653589793/180.;
static double orientationCosHalf(const Vec& a, const Vec& b) {
    double dot = 0;
    for (int i = 3; i < 7; ++i) dot += a[i]*b[i];
    return std::abs(dot);
}
static bool sameOrientation(const Vec& a, const Vec& b, double limitDeg = 1.) {
    return orientationCosHalf(a,b) >= std::cos(.5*limitDeg*rad);
}
// Left multiplication in BASE. Rotate both the TCP orientation and the
// measured flange-to-TCP lever, including any off-axis tool translation.
static Vec aboutFlange(const Vec& p, const Vec& pivot, const Vec& rotation, double fraction) {
    const double theta = norm(rotation);
    const double c = std::cos(.5*theta*fraction), k = std::sin(.5*theta*fraction)/theta;
    const double x = k*rotation[0], y = k*rotation[1], z = k*rotation[2];
    const double a = p[0]-pivot[0], b = p[1]-pivot[1], e = p[2]-pivot[2];
    const double i = 2*(y*e-z*b), j = 2*(z*a-x*e), l = 2*(x*b-y*a);
    Vec out{
        p[0]+c*i+y*l-z*j, p[1]+c*j+z*i-x*l, p[2]+c*l+x*j-y*i,
        c*p[3]-x*p[4]-y*p[5]-z*p[6], c*p[4]+x*p[3]+y*p[6]-z*p[5],
        c*p[5]+y*p[3]+z*p[4]-x*p[6], c*p[6]+z*p[3]+x*p[5]-y*p[4]};
    pose(out);
    return out;
}
static bool idle(Device& r) {
    return r.isConnected() && r.getMode() == flexiv::IDLE && r.isStopped() && !r.isBusy();
}
enum class Stage { Preflight, Enabling, Idle, Active };
static constexpr const char* stageNames[] = {"preflight","enabling","idle","active"};
static flexiv::Mode expectedMode(Stage stage) {
    return stage == Stage::Active ? flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE : flexiv::IDLE;
}
// A disengaged field means this guard had not yet read that getter. The
// diagnostic read following a failure can see a different controller state.
struct ControllerStatus {
    std::optional<bool> connected, estopReleased, recovery, fault, operational, busy, stopped;
    std::optional<flexiv::Mode> mode;
};
// Constructed at the exact failed guard, before the exception unwinds or stop changes the mode.
struct ControllerStatusError {
    Stage stage;
    const char* reason;
    ControllerStatus guard;
    Clock::time_point at = Clock::now();
    std::chrono::system_clock::time_point utc = std::chrono::system_clock::now();
};
// Keep only successful guards here. The triggering guard already has its own
// timestamp in ControllerStatusError. This thread processes one segment at a
// time and finish() never appends to this history.
struct ModeHistory {
    struct Sample { Clock::time_point at; Stage stage; ControllerStatus status; };
    std::array<Sample,31> rows{};
    size_t next = 0, count = 0;
    std::optional<Clock::time_point> modeRequestAt, modeReturnAt;

    void reset() noexcept {
        next = count = 0;
        modeRequestAt.reset();
        modeReturnAt.reset();
    }
    void record(Clock::time_point at, Stage stage, const ControllerStatus& status) noexcept {
        rows[next] = {at, stage, status};
        next = (next+1) % rows.size();
        if (count < rows.size()) ++count;
    }
};
static thread_local ModeHistory modeHistory;

// One isolated readiness drop per persistent pick/place, at rest only. The
// caller must complete the read-only hold before accepting a command. A
// second false read (including during the hold) always trips the usual guard.
struct HandoffReview {
    static constexpr int required=3;
    static constexpr auto spacing=5ms, maximum=40ms;
    std::optional<ControllerStatusError> loss;
    const char* phase=nullptr;
    int seq=0, lastAction=-1, ready=0;
    Clock::time_point completed{};

    void flush() const {
        if (!loss) return;
        using Ns=std::chrono::nanoseconds;
        std::cout << "PK TRACE {\"event\":\"STACK9_READY_RECHECK\",\"seq\":" << seq
                  << ",\"guest_ns\":" << std::chrono::duration_cast<Ns>(loss->at.time_since_epoch()).count()
                  << ",\"guest_unix_ns\":" << std::chrono::duration_cast<Ns>(loss->utc.time_since_epoch()).count()
                  << ",\"read_phase\":\"" << phase << "\",\"last_started_action_index\":" << lastAction
                  << ",\"initial_operational\":false,\"ready_samples\":" << ready
                  << ",\"required_samples\":" << required << ",\"max_ms\":" << maximum.count()
                  << ",\"recovered\":" << (completed==Clock::time_point{} ? "false" : "true")
                  << ",\"completed_guest_ns\":";
        if (completed==Clock::time_point{}) std::cout << "null";
        else std::cout << std::chrono::duration_cast<Ns>(completed.time_since_epoch()).count();
        std::cout << "}" << std::endl;
    }
};

// Active also covers mode-switch settling and stationary action boundaries.
// Only an in-flight trajectory in the persistent Stack9 session uses the
// sample's fault monitoring policy. Unpolled fields stay null in diagnostics.
enum class GuardContext { Standard, Stack9Trajectory };
static ControllerStatus checkStatus(Device& r, Stage stage, GuardContext context=GuardContext::Standard,
                                    HandoffReview* hold=nullptr) {
    ControllerStatus guard;
    auto check = [&](std::optional<bool>& field, bool value, bool expected, const char* reason) {
        field = value;
        if (value != expected) throw ControllerStatusError{stage,reason,guard};
    };
    check(guard.connected, r.isConnected(), true, "disconnected");
    check(guard.estopReleased, r.isEstopReleased(), true, "estop_not_released");
    check(guard.recovery, r.isRecoveryState(), false, "recovery");
    check(guard.fault, r.isFault(), false, "fault");
    const bool active = stage == Stage::Active;
    if (stage == Stage::Idle || (active && context == GuardContext::Standard)) {
        guard.operational=r.isOperational();
        if (!*guard.operational) {
            ControllerStatusError loss{stage,"not_operational",guard};
            if (!active || !hold || hold->loss) throw loss;
            hold->loss=loss; // Still check mode, wrench, speed and pose on this very read.
        }
    }
    // Like the RDK 0.8 pure-motion example, poll faults during a move.
    // Mode is verified before dispatch and at handoffs. A send exception
    // still terminates the segment; never retry or switch modes in flight.
    if (!active || context != GuardContext::Stack9Trajectory) {
        guard.mode = r.getMode();
        if (*guard.mode != expectedMode(stage))
            throw ControllerStatusError{stage,"unexpected_robot_mode",guard};
    }
    const auto modeAt = Clock::now();
    if (!active) {
        check(guard.busy, r.isBusy(), false, "busy");
        // Only the acknowledged brake-release transition can wait for this bit.
        // No motion or IO is accepted here. The force guard remains active.
        if (stage != Stage::Enabling) check(guard.stopped, r.isStopped(), true, "not_stopped");
    }
    if (guard.operational.value_or(true)) modeHistory.record(modeAt,stage,guard);
    return guard;
}
static void checkOperationalTransition(bool actual, bool expected) {
    if (actual == expected) return;
    ControllerStatus guard;
    guard.operational = actual;
    throw ControllerStatusError{Stage::Preflight,
                                expected ? "not_operational" : "unexpected_operational",guard};
}
static constexpr double defaultLinearLimit = .015;
static constexpr double stack9CruiseSpeed = .080;
// Stack9 application guard only. Translation profile speeds were doubled;
// keep the measured-speed ceiling at twice its previous 60 mm/s setting.
static constexpr double stack9MeasuredCeiling = .120;
static constexpr double stack9SpeedMargin = .010;
// The multiplier applies to the whole application-level feedback threshold.
// Never apply it to the trajectory, joint controller, or settling criteria.
static constexpr double stack9LimitScale = 2.;
static double feedbackSpeedLimit(Stage stage, double stack9Reference) {
    require(std::isfinite(stack9Reference) && stack9Reference >= 0. &&
            stack9Reference <= stack9CruiseSpeed, "invalid_speed_reference");
    if (stage != Stage::Active || stack9Reference == 0.) return defaultLinearLimit;
    return std::min(stack9MeasuredCeiling,
        stack9LimitScale*std::max(defaultLinearLimit,stack9Reference+stack9SpeedMargin));
}
// Stack9 Home only, between issuing enable and the first operational sample.
// The first ready sample itself is guarded. A later status change can never
// re-open this interval, even if the robot has not settled yet.
struct Stack9BrakeRelease {
    bool readySeen = false, operational = false;
    int samples = 0;
    double peakLinear = 0., peakAngular = 0.;

    bool recordOnly(Device& r, const flexiv::RobotStates& s) {
        operational = r.isOperational();
        readySeen = readySeen || operational;
        if (readySeen) return false;
        ++samples;
        peakLinear = std::max(peakLinear,norm(s.tcpVel));
        peakAngular = std::max(peakAngular,norm(s.tcpVel,3));
        return true;
    }

    void report() const {
        std::cout << std::setprecision(10) << "PK BRAKE_RELEASE samples=" << samples
                  << " ready_seen=" << (readySeen ? 1 : 0)
                  << " peak_mm_s=" << peakLinear*1000.
                  << " peak_rad_s=" << peakAngular << std::endl;
    }
};
static constexpr double forceLimitN = 10., torqueLimitNm = 1.5;
struct WrenchRow {
    std::size_t id;
    int seq;
    const char* phase;
    Stage stage;
    Clock::time_point at;
    std::chrono::system_clock::time_point utc;
    double force, torque;
    std::array<double,6> base{}, tcp{};
    bool hasTcp = false;

    void fields() const {
        std::cout << "\"sample_id\":" << id
                  << ",\"force_N\":" << force << ",\"torque_Nm\":" << torque
                  << ",\"force_limit_hit\":" << (force >= forceLimitN ? "true" : "false")
                  << ",\"torque_limit_hit\":" << (torque >= torqueLimitNm ? "true" : "false");
    }
    static void vector6(const std::array<double,6>& v) {
        std::cout << '[';
        for (std::size_t i=0; i<v.size(); ++i) std::cout << (i ? "," : "") << v[i];
        std::cout << ']';
    }
    void write() const {
        using Ns = std::chrono::nanoseconds;
        std::cout << std::setprecision(17) << "PK WRENCH {";
        fields();
        std::cout << ",\"seq\":" << seq << ",\"read_phase\":\"" << phase
                  << "\",\"stage\":\"" << stageNames[static_cast<int>(stage)]
                  << "\",\"guest_ns\":" << std::chrono::duration_cast<Ns>(at.time_since_epoch()).count()
                  << ",\"guest_unix_ns\":" << std::chrono::duration_cast<Ns>(utc.time_since_epoch()).count()
                  << ",\"ext_wrench_base_N_Nm\":";
        vector6(base);
        std::cout << ",\"ext_wrench_tcp_N_Nm\":";
        if (hasTcp) vector6(tcp); else std::cout << "null";
        std::cout << "}\n";
    }
};
struct WrenchTrip {
    WrenchRow row;
    flexiv::RobotStates feedback;
};
// Piggyback rows on the next state flush. A tripping sample is never printed
// in the guard: retain the exact RDK return, stop first, then drain the tail.
struct WrenchLog {
    bool enabled;
    std::size_t count = 0;
    std::vector<WrenchRow> pending;
    std::optional<WrenchTrip> trip;

    explicit WrenchLog(bool on) : enabled(on) {
        if (enabled) pending.reserve(48);  // 2 s warmup at 50 ms, then two per exchange
    }
    void observe(flexiv::RobotStates& s, const ControllerStatus& guard, Stage stage,
                 int seq, const char* phase) {
        const double force = norm(s.extWrenchInBase), torque = norm(s.extWrenchInBase,3);
        const bool hit = force >= forceLimitN || torque >= torqueLimitNm;
        if (!enabled) {
            require(!hit, "wrench_limit");
            return;
        }
        WrenchRow row{++count, seq, phase, stage, Clock::now(), std::chrono::system_clock::now(),
                      force, torque};
        std::copy_n(s.extWrenchInBase.begin(),6,row.base.begin());
        const auto& tcp = s.extWrenchInTcp;
        row.hasTcp = tcp.size()==6 && std::all_of(tcp.begin(),tcp.end(),[](double v){return std::isfinite(v);});
        if (row.hasTcp) std::copy_n(tcp.begin(),6,row.tcp.begin());
        if (hit) {
            trip.emplace(WrenchTrip{row,std::move(s)});
            throw ControllerStatusError{stage,"wrench_limit",guard,row.at,row.utc};
        }
        pending.push_back(row);
    }
    void drain() {
        for (const auto& row : pending) row.write();
        pending.clear();
    }
};
static flexiv::RobotStates sample(Device& r, Stage stage, WrenchLog& log, int seq,
                                  const char* phase, bool warming = false,
                                  double commandedLinearSpeed = 0., Stack9BrakeRelease* brake = nullptr,
                                  GuardContext context = GuardContext::Standard, HandoffReview* hold = nullptr) {
    const auto guard = checkStatus(r,stage,context,hold);
    // Only the accepted exchange sample may carry the before/after label.
    // Internal hold reads have unique wrench IDs but share the wire sequence.
    if (hold && hold->loss) phase="handoff_unready";
    flexiv::RobotStates s;
    r.getRobotStates(s);
    valid(s.extWrenchInBase, 6);
    valid(s.tcpVel, 6);
    log.observe(s,guard,stage,seq,phase);
    // Only a running Stack9 translation supplies a nonzero reference. Both
    // feedback samples are checked against the last issued profile point.
    const bool releaseOnly = stage == Stage::Enabling && brake && brake->recordOnly(r,s);
    const double limit = feedbackSpeedLimit(stage,commandedLinearSpeed);
    if (!releaseOnly && (norm(s.tcpVel) >= limit || norm(s.tcpVel, 3) >= .08)) {
        std::cout << std::setprecision(7) << "PK SPEED_LIMIT tcp_mm_s=" << norm(s.tcpVel)*1000.
                  << " limit_mm_s=" << limit*1000. << " angular_rad_s=" << norm(s.tcpVel,3)
                  << " angular_limit_rad_s=0.08 stack9_reference_mm_s=" << commandedLinearSpeed*1000.;
        if (brake) std::cout << " operational=" << (brake->operational ? 1 : 0)
                            << " ready_seen=" << (brake->readySeen ? 1 : 0);
        std::cout << std::endl;
        throw std::runtime_error("speed_limit");
    }
    for (auto* p : {&s.tcpPose, &s.flangePose}) {
        // Only tolerate the RDK's exact uninitialized pose during passive startup.
        if (warming && (*p == Vec{0,0,0,1,0,0,0} || *p == Vec(7,0.))) continue;
        pose(*p);
    }
    return s;
}
static bool quiet(const flexiv::RobotStates& s) {
    return norm(s.tcpVel) <= .003 && norm(s.tcpVel, 3) <= .03;
}
static void warmup(Device& r, WrenchLog& log) {
    const auto end = Clock::now()+2s;
    int validSamples = 0;
    while (Clock::now() < end) {
        if (cancelled) throw Stop{};
        const auto s = sample(r,Stage::Preflight,log,0,"warmup",true);
        require(quiet(s), "not_stationary");
        if (norm(s.tcpPose) > 1e-6 && norm(s.flangePose) > 1e-6) ++validSamples;
        else validSamples = 0;
        if (validSamples >= 3) return;
        std::this_thread::sleep_for(50ms);
    }
    throw std::runtime_error("telemetry_not_ready");
}

struct Request {
    int seq = 0;
    std::string op;
    Vec delta{0.,0.,0.};
    Clock::time_point sent;
    int armReviewSeq=0;
};
static bool homeMotion(const std::string& op) {
    return op == "HOME_LIFT" || op == "HOME_MOVE" || op == "HOME_TURN";
}
static bool stackLine(const std::string& op) {
    return op == "STACK_UP" || op == "STACK_ACROSS" || op == "STACK_DOWN";
}
// No pipelining. A complete STOP supersedes any command sharing its read.
static double lineLimit(const std::string& op, bool smooth) {
    if (op == "ALIGN") return smooth ? .410 : .010;
    if (op == "HOME_MOVE") return smooth ? .420 : .010;
    if (op == "HOME_LIFT") return smooth ? .120 : .010;
    if (op == "DESCEND") return smooth ? .090 : .010;
    return .012;
}
static Request exchange(WrenchLog& log, int seq, const char* phase, const Vec& p, bool smooth = false,
                        const flexiv::RobotStates* jointSample = nullptr) {
    if (cancelled) throw Stop{};
    Request req;
    req.seq = seq;
    req.sent = Clock::now();
    // The same RDK read supplies flange, measured q, TCP and the before-exchange
    // wrench timestamp. Keep moving heartbeats unchanged and never sample again
    // here or expose a command to write joint positions.
    std::chrono::nanoseconds::rep jointNs = 0;
    if (jointSample) {
        valid(jointSample->q,7);
        valid(jointSample->tcpPose,7);
        require(!log.pending.empty() && log.pending.back().seq==seq &&
                std::string_view(log.pending.back().phase)=="before_exchange","missing_joint_sample_time");
        jointNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
            log.pending.back().at.time_since_epoch()).count();
    }
    log.drain();
    std::cout << "PK STATE " << seq << ' ' << phase << std::setprecision(16);
    for (int i : {0,1,2,4,5,6,3}) std::cout << ' ' << p[i];
    if (jointSample) {
        std::cout << " JQ " << jointNs;
        for (double value : jointSample->q) std::cout << ' ' << value;
        for (int i : {0,1,2,4,5,6,3}) std::cout << ' ' << jointSample->tcpPose[i];
    }
    std::cout << std::endl;
    require(bool(std::cout), "state_channel_closed");
    std::string line;
    while (line.find('\n') == std::string::npos) {
        if (cancelled) throw Stop{};
        require(Clock::now()-req.sent < 500ms, "heartbeat_timeout");
        pollfd fd{STDIN_FILENO, POLLIN, 0};
        int n = poll(&fd, 1, 10);
        if (cancelled) throw Stop{};
        if (!n) continue;
        require(n > 0 && (fd.revents & POLLIN), "host_closed");
        char bytes[160];
        auto count = read(STDIN_FILENO, bytes, sizeof(bytes));
        require(count > 0, "host_eof");
        line.append(bytes, count);
        require(line.size() <= 160, "invalid_frame");
    }
    if (line.rfind("STOP\n",0) == 0 || line.find("\nSTOP\n") != std::string::npos)
        throw Stop{line=="STOP\n"};
    require(line.find('\n') == line.size()-1, "pipelined_command");
    std::istringstream input(line);
    std::string id, extra;
    require(bool(input >> req.op >> id) && id == std::to_string(seq), "invalid_sequence");
    if (req.op=="ROUTE_STEP") {
        std::string approval;
        if (input >> approval) {
            require(approval=="ARM_OK","unexpected_arguments");
            require(bool(input >> req.armReviewSeq) && req.armReviewSeq>0 &&
                    req.armReviewSeq<seq,"invalid_arm_review");
        }
    } else if (stackLine(req.op)) {
        // Absolute TCP XYZ only. The guest owns the fixed observation
        // orientation on the last empty return. No wire quaternion is accepted.
        for (double& v : req.delta)
            require(bool(input >> v) && std::isfinite(v), "invalid_stack_endpoint");
        checkBaseRadius(req.delta);
    } else if (req.op == "JOG") {
        std::string axis, mm;
        require(bool(input >> axis >> mm) && axis.size()==2 && axis[0]>='X' && axis[0]<='Z' &&
                (axis[1]=='+' || axis[1]=='-') && (mm=="1" || mm=="5" || mm=="10"), "invalid_jog");
        req.delta[axis[0]-'X']=(axis[1]=='+' ? .001 : -.001)*std::stoi(mm);
    } else if (req.op == "MOVE" || req.op == "ALIGN" || req.op == "TURN" || req.op == "DESCEND" || homeMotion(req.op)) {
        const bool turn = req.op == "TURN" || req.op == "HOME_TURN";
        for (double& v : req.delta) {
            require(bool(input >> v) && std::isfinite(v), "invalid_motion");
            v *= turn ? rad : .001;
        }
        require(norm(req.delta) > 1e-10 &&
                norm(req.delta) <= (turn ? 3*rad+1e-12 :
                    lineLimit(req.op,smooth)+(req.op=="MOVE" ? 1e-12 : 1e-9)), "step_limit");
        if (req.op == "HOME_TURN")
            require(norm(req.delta) <= (2.95 + 1e-8)*rad, "step_limit");
    }
    require(!(input >> extra), "unexpected_arguments");
    return req;
}
static void requireNoPendingInput() {
    if (cancelled) throw Stop{};
    pollfd fd{STDIN_FILENO,POLLIN,0};
    // Any additional pending input (including EOF) invalidates this command.
    if (poll(&fd,1,0) != 0) throw Stop{};
}
static void fresh(const Request& c, Clock::time_point deadline) {
    requireNoPendingInput();
    require(Clock::now() < deadline, "session_timeout");
    require(Clock::now()-c.sent < (c.op == "PONG" ? 500ms : 150ms), "stale_reply");
}

// A single, already authorized Stack9 translation runs on the guest clock.
// The host can veto motion at any time. A heartbeat never authorizes IO,
// another endpoint, or a change of mode. Do not queue replies across legs.
class MovingHeartbeat {
    int flags;
    std::string line;
    Clock::time_point issued{}, confirmed{};
    int outstanding = 0;
public:
    int challenges = 0;
    double maxReplyMs = 0.;
    MovingHeartbeat() : flags(fcntl(STDOUT_FILENO,F_GETFL)) {
        // A stalled telemetry consumer must not block the next device check.
        require(flags >= 0 && fcntl(STDOUT_FILENO,F_SETFL,flags | O_NONBLOCK)==0,
                "moving_channel_unavailable");
    }
    MovingHeartbeat(const MovingHeartbeat&) = delete;
    ~MovingHeartbeat() {
        if (fcntl(STDOUT_FILENO,F_SETFL,flags)<0) cancelled=1;
    }
    bool waiting() const { return outstanding!=0; }
    void publish(WrenchLog& log,int seq,const Vec& p) {
        log.drain();
        if (!waiting()) {
            issued=Clock::now();
            outstanding=seq;
            ++challenges;
            std::cout << "PK STATE " << seq << " MOVING" << std::setprecision(16);
            for (int i : {0,1,2,4,5,6,3}) std::cout << ' ' << p[i];
            std::cout << '\n';
        }
        std::cout.flush();
        require(bool(std::cout),"moving_output_blocked");
    }
    void receive(Clock::time_point end) {
        for (;;) {
            if (cancelled) throw Stop{};
            pollfd fd{STDIN_FILENO,POLLIN,0};
            const int count=poll(&fd,1,0);
            if (cancelled) throw Stop{};
            if (count==0) break;
            require(count>0 && (fd.revents & POLLIN),"host_closed");
            char bytes[160];
            const auto n=read(STDIN_FILENO,bytes,sizeof(bytes));
            require(n>0,"host_closed");
            line.append(bytes,n);
            if (line.rfind("STOP\n",0)==0 || line.find("\nSTOP\n")!=std::string::npos)
                throw Stop{};
            require(waiting() && line.size()<=sizeof(bytes),"pipelined_command");
            const auto split=line.find('\n');
            if (split==std::string::npos) continue;
            require(split==line.size()-1,"pipelined_command");
            require(line=="PONG "+std::to_string(outstanding)+"\n","invalid_sequence");
            const auto age=Clock::now()-issued;
            require(age<150ms,"movement_heartbeat");
            maxReplyMs=std::max(maxReplyMs,std::chrono::duration<double,std::milli>(age).count());
            // A late acknowledgement only clears the wire. It cannot renew
            // the lease. Wait for a new, timely challenge before resuming.
            if (age<30ms) confirmed=issued;
            else confirmed={};
            outstanding=0;
            line.clear();
        }
        const auto now=Clock::now();
        require(now<end,"session_timeout");
        require(!waiting() || now-issued<150ms,"movement_heartbeat");
    }
    bool permits(Clock::time_point end) {
        receive(end);
        const auto now=Clock::now();
        return line.empty() && confirmed!=Clock::time_point{} && now-confirmed<40ms &&
               (!waiting() || now-issued<30ms);
    }
};
static void done(int seq, const std::string& op) {
    std::cout << "PK DONE " << seq << ' ' << op << std::endl;
    require(bool(std::cout), "output_closed");
}

static void checkLineStart(const flexiv::RobotStates& s, const Vec& goal);
static void diagnosticVector(const Vec& v, size_t size, bool isPose);

static Vec configuredStationTcp(const Vec& flange) {
    const double w=flange[3], x=flange[4], y=flange[5], z=flange[6];
    Vec expected=flange;
    expected[0]+=.4*(x*z+w*y);
    expected[1]+=.4*(y*z-w*x);
    expected[2]+=.2*(1-2*(x*x+y*y));
    return expected;
}
static constexpr double toolPositionM = .0001, toolAngleDeg = .05;
static bool stationTool(const Vec& tcp, const Vec& flange) {
    return distance(tcp,configuredStationTcp(flange))<=toolPositionM &&
           sameOrientation(tcp,flange,toolAngleDeg);
}
static constexpr double maxHomeLegM = .550;
// Only the first measured, direct station-start-open is eligible for two
// turn groups. The original 15 degree bound still applies to each group.
static constexpr double homeGroupDeg=15.;
static constexpr double angleRoundoffDeg=1e-10;
static void checkEntryEnvelope(const Vec& tcp, const Vec& home) {
    require(distance(tcp,home)<=maxHomeLegM && sameOrientation(tcp,home,homeGroupDeg+angleRoundoffDeg),
            "entry_outside_overhead_envelope");
}
static void checkSplitEnvelope(const Vec& tcp, const Vec& home) {
    require(distance(tcp,home)<=maxHomeLegM &&
            sameOrientation(tcp,home,2*homeGroupDeg+angleRoundoffDeg),
            "entry_outside_overhead_envelope");
}

// Station01, 20261224 record-tcp sample 20 of each capture, RDK wxyz.
// These are posture guards, never motion targets. Bind TCP and all joints
// to one record and keep the settled record pinned until the first step.
struct ReviewedPosture { Vec tcp, joints; };
static const ReviewedPosture* matchRecordedStart(const flexiv::RobotStates& s) {
    static const auto records=[] {
        std::array<ReviewedPosture,2> a{{
            {{.2919491231441498,-.3186796009540558,.10962994396686554,
              .016126537695527077,.23939667642116547,.9707241058349609,-.011127840727567673},
             {-.1985142082,-.09519681334,-.3697156608,2.49465394,.04093016684,1.032811642,-.1209109277}},
            {{.2905704081058502,-.31664595007896423,.10886217653751373,
              .015282884240150452,.2471199482679367,.9688371419906616,-.007260320708155632},
             {-.2002037764,-.09435988218,-.3682327569,2.493693113,.05257419124,1.026765943,-.1151799113}}
        }};
        for (auto& rec:a) pose(rec.tcp);
        return a;
    }();
    const ReviewedPosture* match=nullptr;
    for (const auto& rec:records) {
        if (distance(s.tcpPose,rec.tcp)<=.002 && sameOrientation(s.tcpPose,rec.tcp,.25)) {
            require(!match,"entry_ambiguous_posture");
            match=&rec;
        }
    }
    valid(s.q,7);
    if (!match) return nullptr; // Requires a separate measured anchor and live arm review.
    for (size_t i=0;i<7;++i)
        require(std::abs(s.q[i]-match->joints[i])<=.25*rad,"entry_reviewed_joint_mismatch");
    return match;
}

static void checkStartAnchor(const flexiv::RobotStates& s,const ReviewedPosture& anchor) {
    valid(s.q,7);
    require(distance(s.tcpPose,anchor.tcp)<=.002 && sameOrientation(s.tcpPose,anchor.tcp,.25),
            "entry_outside_overhead_envelope");
    for (size_t i=0;i<7;++i)
        require(std::abs(s.q[i]-anchor.joints[i])<=.25*rad,"entry_reviewed_joint_mismatch");
}

// Records are keyed to the corresponding WRENCH read. Stop/finish never waits
// for trace I/O. Keep both readings of each 33 ms exchange, for at most 15 s.
struct BrakeToolSample {
    std::size_t id;
    int seq;
    const char* phase;
    Clock::time_point at;
    std::chrono::system_clock::time_point utc;
    bool operational, toolOk;
    Vec tcp, flange;
    double positionMm, angleDeg, speedMmS, angularRadS;

    void write() const {
        using Ns=std::chrono::nanoseconds;
        std::cout << std::setprecision(17)
                  << "PK TRACE {\"event\":\"BRAKE_TOOL_SAMPLE\",\"sample_id\":" << id
                  << ",\"seq\":" << seq << ",\"read_phase\":\"" << phase
                  << "\",\"guest_ns\":" << std::chrono::duration_cast<Ns>(at.time_since_epoch()).count()
                  << ",\"guest_unix_ns\":" << std::chrono::duration_cast<Ns>(utc.time_since_epoch()).count()
                  << ",\"operational\":" << (operational ? "true" : "false")
                  << ",\"tool_ok\":" << (toolOk ? "true" : "false")
                  << ",\"position_error_mm\":" << positionMm << ",\"rotation_error_deg\":" << angleDeg
                  << ",\"position_limit_mm\":" << toolPositionM*1000. << ",\"rotation_limit_deg\":" << toolAngleDeg
                  << ",\"speed_mm_s\":" << speedMmS << ",\"angular_rad_s\":" << angularRadS
                  << ",\"tcp_m_xyzw\":";
        diagnosticVector(tcp,7,true);
        std::cout << ",\"flange_m_xyzw\":";
        diagnosticVector(flange,7,true);
        std::cout << "}\n";
    }
};

// Only Stack9 Home permits a bounded settling interval after brake release.
// The authorization origin never follows the arm. Only the quiet-window
// reference can be reset. Both samples of each heartbeat must qualify.
struct Stack9Enable {
    Stack9BrakeRelease brake;
    const ReviewedPosture* reviewedStart=nullptr;
    bool split=false;
    Vec origin, anchor;
    Clock::time_point since{}, last{};
    std::optional<Clock::time_point> mismatchSince;
    std::vector<BrakeToolSample> toolSamples;
    int consecutive = 0;
    double peakLinear = 0., peakAngular = 0.;

    void checkBounds(const Vec& tcp, const Vec& home) const {
        checkBaseRadius(tcp);
        if (split) checkSplitEnvelope(tcp,home);
        else checkEntryEnvelope(tcp,home);
        require(distance(origin,tcp)<=.005 && sameOrientation(origin,tcp,1.),
                "enable_pose_shift");
    }
    void check(const flexiv::RobotStates& s, const Vec& home) const {
        require(stationTool(s.tcpPose,s.flangePose),"entry_wrong_tool");
        checkBounds(s.tcpPose,home);
        if (split)
            require(matchRecordedStart(s)==reviewedStart,"entry_outside_overhead_envelope");
    }
    bool measure(const flexiv::RobotStates& s, const Vec& home, const WrenchLog& log) {
        require(log.enabled && !log.pending.empty() && toolSamples.size()<1024,"enable_trace_missing");
        const auto& row=log.pending.back();
        const auto& tcp=s.tcpPose;
        const auto expected=configuredStationTcp(s.flangePose);
        const bool ok=stationTool(tcp,s.flangePose);
        const double angle=2.*std::acos(std::min(1.,orientationCosHalf(tcp,s.flangePose)))/rad;
        toolSamples.push_back({row.id,row.seq,row.phase,row.at,row.utc,brake.operational,ok,tcp,
                               s.flangePose,1000.*distance(tcp,expected),angle,
                               1000.*norm(s.tcpVel),norm(s.tcpVel,3)});
        // A disagreement can never hide an out-of-bounds pose. During the
        // brake transition only PONG/STOP are allowed, never motion or IO.
        checkBounds(tcp,home);
        if (!ok) checkBounds(expected,home);
        return ok;
    }
    bool stable(const Vec& p) const {
        return distance(anchor,p)<=.00065 && sameOrientation(anchor,p,.25);
    }
    bool observe(const flexiv::RobotStates& a, const flexiv::RobotStates& b, bool stopped, bool toolsOk) {
        const auto now = Clock::now();
        peakLinear = std::max({peakLinear,norm(a.tcpVel),norm(b.tcpVel)});
        peakAngular = std::max({peakAngular,norm(a.tcpVel,3),norm(b.tcpVel,3)});
        if (!stopped || !quiet(a) || !quiet(b)) {
            consecutive = 0;
            mismatchSince.reset();
            return false;
        }
        if (!toolsOk) {
            consecutive=0;
            if (!mismatchSince) mismatchSince=now;
            require(now-*mismatchSince<500ms,"entry_wrong_tool");
            return false;
        }
        mismatchSince.reset();
        if (!consecutive || now-last>120ms || !stable(a.tcpPose) || !stable(b.tcpPose)) {
            consecutive = 0;
            anchor = a.tcpPose;
            since = now;
            if (!stable(b.tcpPose)) return false;
        }
        last = now;
        return ++consecutive>=7 && now-since>=500ms;
    }
};

static void requireRoutePose(const Vec& tcp, const Vec& origin);

// --enable only permits the handshake. ENABLE must still answer its own
// fresh, stationary DISABLED observation. No control mode or IO is selected.
static void awaitEnable(Device& r, int& seq, bool& issued, Stack9Enable& release, const Vec* home,
                        WrenchLog& log, const Vec* routeOrigin=nullptr,
                        flexiv::RobotStates* settledStart=nullptr) {
    auto end = Clock::now()+60s;
    int request = 0, ready = 0;
    for (;;) {
        const auto cycle = Clock::now();
        require(cycle < end, issued ? "enable_timeout" : "session_timeout");
        const auto stage = issued ? Stage::Enabling : Stage::Preflight;
        auto* brake = issued && home ? &release.brake : nullptr;
        const auto before = sample(r,stage,log,seq,"enable_before",false,0.,brake);
        if (routeOrigin && !issued) requireRoutePose(before.tcpPose,*routeOrigin);
        const bool beforeOk=!brake || release.measure(before,*home,log);
        if (!brake) require(quiet(before), "not_stationary");
        const bool settled = issued && (brake ? brake->operational : r.isOperational()) && r.isStopped();
        if (!issued) checkOperationalTransition(r.isOperational(),false);
        const auto c = exchange(log,seq++, issued ? "ENABLING" : "DISABLED", before.flangePose);
        fresh(c,end);
        const auto after = sample(r,stage,log,c.seq,"enable_after",false,0.,brake);
        if (routeOrigin && !issued) requireRoutePose(after.tcpPose,*routeOrigin);
        const bool afterOk=!brake || release.measure(after,*home,log);
        if (!brake) require(quiet(after), "not_stationary");
        checkStatus(r,stage);
        if (!issued) {
            checkOperationalTransition(r.isOperational(),false);
            require(c.op == "PONG" || c.op == "ENABLE", "enable_required");
            if (c.op == "ENABLE") {
                if (home) {
                    release.origin = before.tcpPose;
                    release.check(before,*home);
                    release.check(after,*home);
                    require(distance(before.tcpPose,after.tcpPose)<=.00065 &&
                            sameOrientation(before.tcpPose,after.tcpPose,.25),"enable_start_unstable");
                }
                fresh(c,end);
                request = c.seq;
                issued = true; // stop even if enable throws after releasing brakes
                end = Clock::now()+15s;
                r.enable();
            }
        } else {
            require(c.op == "PONG", "enabling_requires_pong");
            const bool stopped = settled && (brake ? brake->operational : r.isOperational()) && r.isStopped();
            ready = stopped ? ready+1 : 0;
            const bool complete = home ? release.observe(before,after,stopped,beforeOk && afterOk) : ready>=3;
            fresh(c,end);
            if (complete) {
                checkStatus(r,Stage::Idle);
                if (settledStart) {
                    require(home && routeOrigin && stopped && beforeOk && afterOk,"enable_stability_lost");
                    // Only now may a new reviewed pair become the reference.
                    // The independent drift guard still uses the ENABLE reading.
                    if (release.reviewedStart) {
                        release.reviewedStart=matchRecordedStart(before);
                        require(release.reviewedStart,"entry_outside_overhead_envelope");
                    }
                    require(distance(before.tcpPose,after.tcpPose)<=.00065 &&
                            sameOrientation(before.tcpPose,after.tcpPose,.25),"enable_stability_lost");
                    *settledStart=after;
                }
                if (home) {
                    release.check(before,*home);
                    release.check(after,*home);
                }
                if (routeOrigin && !settledStart) {
                    requireRoutePose(before.tcpPose,*routeOrigin);
                    requireRoutePose(after.tcpPose,*routeOrigin);
                }
                if (home) {
                    std::cout << "PK ENABLE_STABLE cycles=" << release.consecutive
                              << " duration_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(
                                    release.last-release.since).count()
                              << " peak_mm_s=" << release.peakLinear*1000.
                              << " peak_rad_s=" << release.peakAngular
                              << " shift_mm=" << distance(release.origin,after.tcpPose)*1000. << std::endl;
                }
                fresh(c,end);
                done(request,"ENABLE");
                // The first IDLE iteration would otherwise poll the same
                // Motive frame as the last ENABLING heartbeat.
                std::this_thread::sleep_for(33ms);
                return;
            }
        }
        std::this_thread::sleep_until(cycle+33ms);
    }
}

// The RDK reports wxyz. All poses sent to Windows are xyz + xyzw in metres.
static void writePose(const Vec& v) {
    std::cout << v[0] << ',' << v[1] << ',' << v[2] << ',' << v[4] << ','
              << v[5] << ',' << v[6] << ',' << v[3];
}

static void diagnosticVector(const Vec& v, size_t size, bool isPose = false) {
    if (v.size() != size || !std::all_of(v.begin(), v.end(), [](double x){ return std::isfinite(x); })) {
        std::cout << "null";
        return;
    }
    std::cout << '[';
    if (isPose) writePose(v);
    else for (size_t i=0; i<v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << ']';
}
static void diagnosticFeedback(const flexiv::RobotStates& s, bool full = false) {
    std::cout << "{\"q_rad\":"; diagnosticVector(s.q,7);
    std::cout << ",\"dq_rad_s\":"; diagnosticVector(s.dq,7);
    std::cout << ",\"tau_Nm\":"; diagnosticVector(s.tau,7);
    std::cout << ",\"tau_ext_Nm\":"; diagnosticVector(s.tauExt,7);
    std::cout << ",\"tcp_base_m_xyzw\":"; diagnosticVector(s.tcpPose,7,true);
    std::cout << ",\"flange_base_m_xyzw\":"; diagnosticVector(s.flangePose,7,true);
    std::cout << ",\"tcp_vel_base_m_s_rad_s\":"; diagnosticVector(s.tcpVel,6);
    std::cout << ",\"ext_wrench_base_N_Nm\":"; diagnosticVector(s.extWrenchInBase,6);
    std::cout << ",\"ext_wrench_tcp_N_Nm\":"; diagnosticVector(s.extWrenchInTcp,6);
    if (full) {
        std::cout << ",\"theta_rad\":"; diagnosticVector(s.theta,7);
        std::cout << ",\"dtheta_rad_s\":"; diagnosticVector(s.dtheta,7);
        std::cout << ",\"tau_des_Nm\":"; diagnosticVector(s.tauDes,7);
        std::cout << ",\"tau_dot_Nm_s\":"; diagnosticVector(s.tauDot,7);
        std::cout << ",\"tcp_des_base_m_xyzw\":"; diagnosticVector(s.tcpPoseDes,7,true);
        std::cout << ",\"camera_base_m_xyzw\":"; diagnosticVector(s.camPose,7,true);
        std::cout << ",\"ft_raw_flange_N_Nm\":"; diagnosticVector(s.ftSensorRaw,6);
    }
    std::cout << '}';
}
static const char* jsonBool(std::optional<bool> v) {
    return !v ? "null" : (*v ? "true" : "false");
}
static const char* modeName(flexiv::Mode mode) {
    switch (mode) {
    case flexiv::UNKNOWN: return "UNKNOWN";
    case flexiv::IDLE: return "IDLE";
    case flexiv::RT_JOINT_TORQUE: return "RT_JOINT_TORQUE";
    case flexiv::RT_JOINT_POSITION: return "RT_JOINT_POSITION";
    case flexiv::NRT_JOINT_POSITION: return "NRT_JOINT_POSITION";
    case flexiv::NRT_PLAN_EXECUTION: return "NRT_PLAN_EXECUTION";
    case flexiv::NRT_PRIMITIVE_EXECUTION: return "NRT_PRIMITIVE_EXECUTION";
    case flexiv::RT_CARTESIAN_MOTION_FORCE_BASE: return "RT_CARTESIAN_MOTION_FORCE_BASE";
    case flexiv::RT_CARTESIAN_MOTION_FORCE_TCP: return "RT_CARTESIAN_MOTION_FORCE_TCP";
    case flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE: return "NRT_CARTESIAN_MOTION_FORCE_BASE";
    case flexiv::NRT_CARTESIAN_MOTION_FORCE_TCP: return "NRT_CARTESIAN_MOTION_FORCE_TCP";
    }
    return "UNRECOGNIZED";
}
static void diagnosticStatus(const ControllerStatus& values) {
    std::cout << "\"connected\":" << jsonBool(values.connected)
              << ",\"estop_released\":" << jsonBool(values.estopReleased)
              << ",\"recovery\":" << jsonBool(values.recovery)
              << ",\"fault\":" << jsonBool(values.fault)
              << ",\"operational\":" << jsonBool(values.operational)
              << ",\"busy\":" << jsonBool(values.busy)
              << ",\"stopped\":" << jsonBool(values.stopped) << ",\"mode_id\":";
    if (values.mode) std::cout << static_cast<int>(*values.mode); else std::cout << "null";
    std::cout << ",\"mode\":";
    if (values.mode) std::cout << '"' << modeName(*values.mode) << '"'; else std::cout << "null";
}
struct ControllerStopSnapshot {
    std::optional<ControllerStatusError> trigger;
    std::optional<Clock::time_point> modeRereadAt, operationalRereadAt, stopCallAt;
    ControllerStatus status;
    flexiv::RobotStates feedback;
    bool feedbackRead = false;
    long long elapsedNs = 0;

    // Only the getters already used by the control loop. No waits, retries, commands,
    // formatting or output here. Stop taking additional reads after one 10-ms motion tick.
    void capture(Device& r, const ControllerStatusError& loss) noexcept {
        trigger = loss;
        auto read = [&](auto captureField) noexcept {
            if (!cancelled && Clock::now() < loss.at+10ms) {
                try { captureField(); } catch (...) {}
            }
        };
        read([&]{ status.connected = r.isConnected(); });
        if (status.connected.value_or(true)) {
            read([&]{
                status.mode = r.getMode();
                modeRereadAt = Clock::now();
            });
            read([&]{
                status.operational = r.isOperational();
                operationalRereadAt = Clock::now();
            });
            read([&]{ status.fault = r.isFault(); });
            read([&]{ status.estopReleased = r.isEstopReleased(); });
            read([&]{ status.recovery = r.isRecoveryState(); });
            read([&]{ status.busy = r.isBusy(); });
            read([&]{ status.stopped = r.isStopped(); });
            read([&]{ r.getRobotStates(feedback); feedbackRead = true; });
        }
        elapsedNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-loss.at).count();
    }

    void flush(int seq, const char* readPhase, int motionSeq, const std::string& op,
               const Vec& demand, const Vec& goal, unsigned part, int lastAction, const char* jaw,
               const flexiv::RobotStates& previous, Clock::time_point previousAt, int previousSeq,
               const std::optional<WrenchTrip>& trip) const {
        if (!trigger) return;
        using Ns = std::chrono::nanoseconds;
        const auto expected = expectedMode(trigger->stage);
        if (trip) {
            seq = trip->row.seq;
            readPhase = trip->row.phase;
        }
        const char* event = trip ? "WRENCH_LIMIT" : std::string_view(trigger->reason) == "not_operational"
                            ? "CONTROLLER_NOT_OPERATIONAL" : "CONTROLLER_STATUS_ERROR";
        std::cout << std::setprecision(17)
                  << "PK TRACE {\"event\":\"" << event << "\",\"reason\":\"" << trigger->reason << '"'
                  << ",\"capture_phase\":\"before_stop\",\"guest_unix_ns\":"
                  << std::chrono::duration_cast<Ns>(trigger->utc.time_since_epoch()).count()
                  << ",\"guest_ns\":" << std::chrono::duration_cast<Ns>(trigger->at.time_since_epoch()).count()
                  << ",\"capture_elapsed_ns\":" << elapsedNs
                  << ",\"stage\":\"" << stageNames[static_cast<int>(trigger->stage)]
                  << "\",\"read_phase\":\"" << readPhase << "\",\"seq\":" << seq
                  << ",\"motion_seq\":" << motionSeq << ",\"motion_op\":";
        if (motionSeq) std::cout << '"' << op << '"'; else std::cout << "null";
        if (trip) {
            std::cout << ',';
            trip->row.fields();
            std::cout << ",\"force_limit_N\":" << forceLimitN << ",\"torque_limit_Nm\":" << torqueLimitNm
                      << ",\"trigger_feedback\":";
            diagnosticFeedback(trip->feedback,true);
        }
        std::cout << ",\"command_tcp_base_m_xyzw\":"; diagnosticVector(demand,7,true);
        std::cout << ",\"goal_tcp_base_m_xyzw\":"; diagnosticVector(goal,7,true);
        std::cout << ",\"part\":";
        if (part) std::cout << part; else std::cout << "null";
        std::cout << ",\"last_started_action_index\":";
        if (lastAction>=0) std::cout << lastAction; else std::cout << "null";
        std::cout << ",\"jaw_last_command\":";
        if (jaw) std::cout << '"' << jaw << '"'; else std::cout << "null";
        std::cout << ",\"guard\":{";
        diagnosticStatus(trigger->guard);
        std::cout << ",\"expected_mode_id\":" << static_cast<int>(expected)
                  << ",\"expected_mode\":\"" << modeName(expected) << "\"},\"status\":{";
        diagnosticStatus(status);
        std::cout << '}';
        if (std::string_view(trigger->reason) == "unexpected_robot_mode" ||
            std::string_view(trigger->reason) == "not_operational") {
            // Format only after the stop path has run. Never request an
            // additional SDK sample, delay a stop or confirm mode by voting.
            // A failed operational guard exits before the mode getter. The
            // two subsequent reads are sequential, not one atomic sample.
            auto timeField = [](const char* name, const std::optional<Clock::time_point>& at) {
                std::cout << ",\"" << name << "\":";
                if (at) std::cout << std::chrono::duration_cast<Ns>(at->time_since_epoch()).count();
                else std::cout << "null";
            };
            timeField("set_mode_request_guest_ns",modeHistory.modeRequestAt);
            timeField("set_mode_return_guest_ns",modeHistory.modeReturnAt);
            timeField("mode_reread_guest_ns",modeRereadAt);
            timeField("operational_reread_guest_ns",operationalRereadAt);
            timeField("stop_call_guest_ns",stopCallAt);
            std::cout << ",\"mode_history\":[";
            auto row = [](const char* source, Clock::time_point at, Stage stage, const ControllerStatus& state) {
                std::cout << "{\"source\":\"" << source << "\",\"guest_ns\":"
                          << std::chrono::duration_cast<Ns>(at.time_since_epoch()).count()
                          << ",\"stage\":\"" << stageNames[static_cast<int>(stage)] << "\""
                          << ",\"mode_read\":" << jsonBool(state.mode.has_value()) << ',';
                diagnosticStatus(state);
                std::cout << '}';
            };
            const auto& h = modeHistory;
            const size_t first = h.next + h.rows.size() - h.count;
            for (size_t i=0; i<h.count; ++i) {
                const auto& item = h.rows[(first+i)%h.rows.size()];
                row("guard",item.at,item.stage,item.status);
                std::cout << ',';
            }
            row("trigger",trigger->at,trigger->stage,trigger->guard);
            if (modeRereadAt || operationalRereadAt) {
                std::cout << ',';
                row("reread",modeRereadAt ? *modeRereadAt : *operationalRereadAt,trigger->stage,status);
            }
            std::cout << ']';
        }
        std::cout << ",\"feedback_read_ok\":" << jsonBool(feedbackRead) << ",\"feedback\":";
        diagnosticFeedback(feedbackRead ? feedback : flexiv::RobotStates{});
        std::cout << ",\"last_good_loop_feedback\":";
        if (previousAt == Clock::time_point{}) std::cout << "null";
        else {
            std::cout << "{\"seq\":" << previousSeq << ",\"guest_ns\":"
                      << std::chrono::duration_cast<Ns>(previousAt.time_since_epoch()).count()
                      << ",\"feedback\":";
            diagnosticFeedback(previous);
            std::cout << '}';
        }
        std::cout << "}" << std::endl;
    }
};

// Keep diagnostic traffic off the heartbeat channel until stop has run.
struct PoseTrace {
    struct Entry {
        const char* event;
        int seq;
        long long ns;
        Vec tcp, flange, commandTcp, commandFlange, joints;
        const char* readPhase = nullptr;
        int referenceSeq = 0, motionSeq = 0;
        bool sentReference = false;
        Vec nominal;
        int overReads = 0;
        double minNominalCos = 1., minCommandCos = 1.;
    };
    std::vector<Entry> entries;
    bool sent = false;
    int activeFrames = 0, turnFrames = 0, firstTurn = 0;
    void add(const char* event, int seq, const flexiv::RobotStates& s,
             const Vec& tcp = {}, const Vec& flange = {}, const char* readPhase = nullptr,
             int referenceSeq = 0, int motionSeq = 0, const Vec& nominal = {}) {
        // Always retain the terminal diagnostic, even after the normal trace budget.
        if (entries.size() >= 480 && !readPhase) return;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
        entries.push_back({event,seq,ns,s.tcpPose,s.flangePose,
                           sent || readPhase ? tcp : Vec{},sent ? flange : Vec{},s.q,
                           readPhase,referenceSeq,motionSeq,sent,nominal});
    }
    void flush() const {
        auto field = [](const char* key, const Vec& pose) {
            std::cout << ",\"" << key << "\":";
            if (pose.empty()) std::cout << "null";
            else { std::cout << '['; writePose(pose); std::cout << ']'; }
        };
        std::cout << std::setprecision(17);
        for (const auto& e : entries) {
            std::cout << "PK TRACE {\"event\":\"" << e.event << "\",\"seq\":" << e.seq
                      << ",\"guest_ns\":" << e.ns;
            field("tcp_m_xyzw",e.tcp);
            field("flange_m_xyzw",e.flange);
            std::cout << ",\"q_rad\":";
            diagnosticVector(e.joints,7);
            field("command_tcp_m_xyzw",e.commandTcp);
            field("command_flange_m_xyzw",e.commandFlange);
            if (e.readPhase) {
                const auto degrees = [&](const Vec& ref) {
                    return 2*std::acos(std::min(1.,orientationCosHalf(e.tcp,ref)))/rad;
                };
                std::cout << ",\"read_phase\":\"" << e.readPhase
                          << "\",\"reference_kind\":\"" << (e.commandTcp.empty() ? "none" :
                                                          e.sentReference ? "sent" : "locked")
                          << "\",\"reference_seq\":" << e.referenceSeq
                          << ",\"motion_seq\":" << e.motionSeq;
                if (e.commandTcp.empty()) {
                    std::cout << ",\"tcp_mm\":null,\"tcp_deg\":null";
                } else {
                    std::cout << ",\"tcp_mm\":" << 1000*distance(e.tcp,e.commandTcp)
                              << ",\"tcp_deg\":" << degrees(e.commandTcp);
                }
                if (!e.nominal.empty()) {
                    std::cout << ",\"nominal_rotation_xyzw\":[" << e.nominal[4] << ',' << e.nominal[5]
                              << ',' << e.nominal[6] << ',' << e.nominal[3] << ']'
                              << ",\"nominal_error_deg\":" << degrees(e.nominal)
                              << ",\"limit_deg\":1.0";
                }
                if (e.overReads) {
                    std::cout << ",\"over_limit_reads\":" << e.overReads
                              << ",\"peak_nominal_error_deg\":" << 2*std::acos(e.minNominalCos)/rad
                              << ",\"peak_command_error_deg\":" << 2*std::acos(e.minCommandCos)/rad;
                }
            }
            std::cout << "}\n";
        }
        std::cout.flush();
    }
};

// These transitions are local to one live session. A keyboard interruption,
// STOP or any error exits the session; nothing automatically requests a return.
struct Home {
    enum class Phase { Idle, Lift, Translate, Rotate, Complete };
    Phase phase = Phase::Idle;
    bool initialUsed = false, returning = false;
    double angle = 0.;
    Vec axis, origin;
    bool active() const { return phase != Phase::Idle && phase != Phase::Complete; }
    void enter(bool openAcknowledged, bool normalMotionStarted, bool closeAcknowledged) {
        require(phase == Phase::Idle, "home_busy");
        // Both routes now require a successful POWER and OPEN. The initial
        // route is available only before any pick motion or CLOSE. A second
        // route requires a completed first Home, then CLOSE followed by OPEN.
        // IO acknowledgements do not prove the physical fingers have opened.
        returning = initialUsed;
        require(openAcknowledged && (returning ? closeAcknowledged :
                !normalMotionStarted && !closeAcknowledged), "home_unavailable");
        initialUsed = true;
        phase = Phase::Lift;
        axis.clear();
        origin.clear();
        angle = 0.;
    }
    void authorize(const Request& c) {
        require(active(), "home_not_started");
        const Phase next = c.op == "HOME_LIFT" ? Phase::Lift :
                           c.op == "HOME_MOVE" ? Phase::Translate : Phase::Rotate;
        require(next >= phase, "home_order");
        phase = next;
        if (phase == Phase::Rotate) {
            angle += norm(c.delta);
            require(angle <= (6. + 1e-8)*rad, "home_turn_budget");
        }
    }
    void finish() {
        require(active(), "home_not_started");
        phase = returning ? Phase::Complete : Phase::Idle;
    }
};

// Integral of a raised-cosine velocity ramp. At every junction acceleration
// is zero and velocity is continuous, including the slow end of a vertical leg.
struct Cruise {
    static constexpr double slowDistance = .020;
    double length = 0., duration = 0., speed = 0., slow = 0., ramp = .5;
    double initialRamp = .5, blend = 1.;
    double slowEnd = 0., blendEnd = 0., blendDistance = 0.;
    bool nearTable = false, reverse = false;
    void plan(double metres, bool vertical, bool down, bool stack9) {
        length = metres;
        reverse = down;
        double fast = .010;
        slow = stack9 ? .020 : .005;
        ramp = initialRamp = .5;
        blend = 1.;
        if (stack9) {
            // Raised-cosine peak acceleration is pi/2 times this slope.
            // Keep the former 20 mm/s per second ramp slope. On a short
            // leg, solve for a feasible peak rather than truncating a ramp.
            constexpr double slope = .040;
            if (vertical && length+1.e-12 >= .045) {
                // 20 mm at the low end, then blend, then brake.
                // d_blend + d_brake = (v^2 - slow^2/2) / slope.
                fast = std::min(stack9CruiseSpeed,
                    std::sqrt((length-slowDistance)*slope+.5*slow*slow));
                blend = (fast-slow)/slope;
                ramp = fast/slope;
                initialRamp = slow/slope;
            } else {
                fast = vertical || length < .008 ? slow :
                    std::min(stack9CruiseSpeed,std::sqrt(length*slope));
                ramp = initialRamp = fast/slope;
                speed = std::min(fast, length/ramp);
                nearTable = false;
                duration = speed > 0. ? length/speed+ramp : .1;
                return;
            }
        }
        slowEnd = slowDistance/slow + .5*initialRamp;
        blendEnd = slowEnd + blend;
        blendDistance = slowDistance + .5*(slow+fast)*blend;
        const double minVertical = blendDistance + .5*fast*ramp;
        nearTable = vertical && length+1.e-12 >= minVertical;
        speed = (vertical && !nearTable) || length < .008 ? slow : fast;
        speed = std::min(speed, length/ramp);
        duration = nearTable ? blendEnd+ramp+std::max(0.,length-minVertical)/fast :
                   (speed > 0. ? length/speed+ramp : .1);
    }
    static constexpr double pi = 3.141592653589793;
    static double ease(double t, double span) {
        return .5*(t - span/pi*std::sin(pi*t/span));
    }
    static double rate(double t, double span) {
        return .5*(1.-std::cos(pi*t/span));
    }
    struct Point { double fraction, speed; };
    Point at(double elapsed) const {
        if (elapsed >= duration || length == 0.) return {1.,0.};
        const double t = reverse ? duration-elapsed : elapsed;
        const double initial = nearTable ? slow : speed;
        double x, v;
        if (t >= duration-ramp) {
            x = length-speed*ease(duration-t,ramp);
            v = speed*rate(duration-t,ramp);
        } else if (t < initialRamp) {
            x = initial*ease(t,initialRamp);
            v = initial*rate(t,initialRamp);
        } else if (!nearTable || t < slowEnd) {
            x = initial*(t-.5*initialRamp);
            v = initial;
        } else if (t < blendEnd) {
            x = slowDistance + slow*(t-slowEnd) + (speed-slow)*ease(t-slowEnd,blend);
            v = slow + (speed-slow)*rate(t-slowEnd,blend);
        } else {
            x = blendDistance + speed*(t-blendEnd);
            v = speed;
        }
        return {std::clamp(reverse ? 1.-x/length : x/length,0.,1.), v};
    }
};

static Vec turnToward(const Vec& p, const Vec& h);

// No motion target. A quiet TCP alone cannot rule out elbow movement.
struct HomeStandstill {
    Vec tcp, flange, q;
    bool empty() const { return q.empty(); }
    void capture(const flexiv::RobotStates& s) {
        valid(s.q,7);
        tcp=s.tcpPose;
        flange=s.flangePose;
        q=s.q;
    }
    bool matches(const flexiv::RobotStates& s) const {
        valid(s.q,7);
        if (empty() || !quiet(s) || distance(tcp,s.tcpPose)>.00065 ||
                distance(flange,s.flangePose)>.00065 ||
                !sameOrientation(tcp,s.tcpPose,.25) || !sameOrientation(flange,s.flangePose,.25))
            return false;
        for (size_t i=0;i<7;++i)
            if (std::abs(q[i]-s.q[i])>.25*rad) return false;
        return true;
    }
};

struct Motion {
    PoseTrace trace;
    Home home;
    // A measured station-route waypoint can be a short lift with a large
    // settle fraction. Give ROUTE_STEP more wall-clock time to settle without
    // changing the timeout of ordinary pick/place motion segments.
    static constexpr auto routeStraightTimeoutMargin = std::chrono::seconds(14);
    static constexpr auto routeTurningTimeoutMargin = std::chrono::seconds(24);
    std::string operation, completion;
    // START stability is independent of MOVE/TURN endpoint acceptance.
    static constexpr double startStabilityM = .00065;
    static constexpr double tcpArrivalM = .002, arrivalDeg = .25;
    HomeStandstill armReview;
    Clock::time_point reviewDeadline{};
    Vec tcp0, flange0, demand, from, to, flangeDemand, flangeFrom, rotation;
    bool turning = false, turnsLocked = false, descending = false;
    bool homeBlend = false;
    double profileTimeScale = 1.;
    bool waitingAtBoundary = false;
    // A diagnostic is bounded to one record per actual translation leg.
    // No trace streaming in the 5 ms servo loop.
    std::optional<size_t> attitudeTrace;
    bool firstReadOutside = false;
    int outsideAtRest = 0;
    bool descentFinished = false;
    bool doubleTravel = false, fastSegment = false;
    bool smooth = false, cruise = false, stack9Session = false;
    Cruise profile;
    double stack9CommandSpeed = 0.;
    int sends = 0;
    double maxGapMs = 0., maxStepMm = 0.;
    double pausedMs = 0., maxReplyMs = 0.;
    int challenges = 0;
    Clock::time_point firstSend, lastSend;
    Vec descentAxis, descentOrigin;
    double turnBudgetUsed = 0;
    int seq = 0, settled = 0, referenceSeq = 0;
    double elapsed = 0, duration = 0;
    Clock::time_point last, deadline;
    double stack9TranslationReference() const {
        if (!stack9Session || !seq || turning || elapsed >= duration)
            return 0.;
        if (!cruise) return fastSegment ? .020 : .010;
        return stack9CommandSpeed;
    }
    void observeStackAttitude(int sampleSeq, const flexiv::RobotStates& s, const char* readPhase,
                              const Vec& nominal, bool before) {
        const bool outside = !sameOrientation(s.tcpPose,nominal,1.);
        if (before) firstReadOutside = outside;
        if (!outside) return;
        if (!attitudeTrace) {
            trace.add("STACK_ORIENTATION_TRANSIENT",sampleSeq,s,demand,flangeDemand,
                      readPhase,referenceSeq,seq,nominal);
            attitudeTrace=trace.entries.size()-1;
        }
        auto& row=trace.entries[*attitudeTrace];
        ++row.overReads;
        row.minNominalCos=std::min(row.minNominalCos,orientationCosHalf(s.tcpPose,nominal));
        row.minCommandCos=std::min(row.minCommandCos,orientationCosHalf(s.tcpPose,demand));
    }
    void captureStart(const flexiv::RobotStates& s) {
        // Fixed until the next verified, stationary segment boundary.
        // demand/flangeDemand remain the interpolation and rotation references.
        tcp0 = s.tcpPose;
        flange0 = s.flangePose;
    }
    void checkSwitch(const flexiv::RobotStates& s) const {
        require(sameOrientation(tcp0,s.tcpPose) && sameOrientation(flange0,s.flangePose),
                "orientation_limit");
        require(distance(s.tcpPose,tcp0) <= .002 && distance(s.flangePose,flange0) <= .002,
                "start_deviation");
    }
    void lockReference(const flexiv::RobotStates& s, int startSeq, int sampleSeq, bool verifyArm) {
        require(demand.empty() && flangeDemand.empty(), "reference_already_set");
        checkSwitch(s);
        // Use a single synchronized pair, never reset the pivot between turns.
        demand = s.tcpPose;
        flangeDemand = s.flangePose;
        referenceSeq = sampleSeq;
        if (verifyArm) {
            require(stationTool(s.tcpPose,s.flangePose),"entry_wrong_tool");
            armReview.capture(s);
            reviewDeadline=Clock::now()+10s;
        }
        trace.add("LOCKED",sampleSeq,s);
        std::cout << std::setprecision(17) << "PK REFERENCE tcp_shift_mm=" << 1000*distance(demand,tcp0)
                  << " flange_shift_mm=" << 1000*distance(flangeDemand,flange0)
                  << " flange_xyz_m=" << flangeDemand[0] << ',' << flangeDemand[1]
                  << ',' << flangeDemand[2] << " start_seq=" << startSeq << " sample_seq=" << sampleSeq
                  << " tcp_m_xyzw=";
        writePose(demand);
        std::cout << " flange_m_xyzw=";
        writePose(flangeDemand);
        std::cout << " pre_flange_m_xyzw=";
        writePose(flange0);
        std::cout << " pre_tcp_m_xyzw=";
        writePose(tcp0);
        if (verifyArm) {
            std::cout << " q_rad=";
            for (size_t i=0;i<7;++i) std::cout << (i ? "," : "") << armReview.q[i];
        }
        std::cout << std::endl;
        require(bool(std::cout), "output_closed");
    }
    void feedback(int sampleSeq, const flexiv::RobotStates& s) {
        if ((turning && seq && seq == trace.firstTurn && ++trace.turnFrames <= 32) ||
            (!seq && trace.activeFrames++ < 16))
            trace.add("FEEDBACK",sampleSeq,s,demand,flangeDemand);
    }
    // Both feedback reads precede this cycle's send. Until the very first send
    // the synchronized post-switch hold pose is the only available reference.
    void checkFeedback(const flexiv::RobotStates& s, int sampleSeq, const char* readPhase,
                       bool monitorSetpoint) {
        require(distance(s.tcpPose,tcp0) <= .600 && distance(s.flangePose,flange0) <= .600,
            "measured_envelope");
        // Only the independent inward and keyboard tools monitor each sent setpoint.
        if (!monitorSetpoint) return;
        const bool aligned = sameOrientation(demand,s.tcpPose);
        if (!aligned || distance(s.tcpPose,demand) > .002) {
            trace.add("TCP_FOLLOWING_LIMIT",sampleSeq,s,demand,flangeDemand,readPhase,referenceSeq,seq);
            throw std::runtime_error(aligned ? "following_limit" : "orientation_limit");
        }
    }
    void planLine(const Request& c, const flexiv::RobotStates& s, Vec& direction, Vec& origin) {
        const double length = norm(c.delta);
        Vec axis = c.delta;
        for (auto& component : axis) component /= length;
        if (direction.empty()) {
            // Keep the previous commanded hold as the line's origin. Never
            // copy a measured lateral tracking residual into the next step.
            direction = axis;
            origin = from;
        }
        require(distance(axis,direction) <= 3e-6,
                descending ? "descent_axis_changed" : "home_lift_axis_changed");
        // Project the requested endpoint onto the original line, retaining
        // measured height but never copying lateral tracking error into it.
        double along = 0., previous = 0.;
        for (int i=0; i<3; ++i) {
            along += (s.tcpPose[i] + c.delta[i] - origin[i])*direction[i];
            previous += (from[i] - origin[i])*direction[i];
        }
        require(along > previous + 1e-10,
                descending ? "descent_no_progress" : "home_lift_no_progress");
        for (int i=0; i<3; ++i) to[i] = origin[i] + along*direction[i];
        require(distance(from,to) <= lineLimit(c.op,smooth)+.002+1e-9, "step_limit");
    }
    // The last, empty Stack9 traverse is the only XYZ command with a rotation.
    // Its arc is expressed in BASE, about the translating TCP. Rotate the flange
    // lever too so that the offset and the flange envelope remain physical.
    Vec returnPoint(const Vec& pose0, double fraction) const {
        auto p = norm(rotation)>0. ? aboutFlange(pose0,from,rotation,fraction) : pose0;
        for (int i=0;i<3;++i) p[i]+=fraction*(to[i]-from[i]);
        return p;
    }
    void begin(const Request& c, const flexiv::RobotStates& s,
               const Vec* observation=nullptr, bool halfArc=false) {
        from = to = demand;
        flangeFrom = flangeDemand;
        operation = completion = c.op;
        turning = c.op == "TURN" || c.op == "HOME_TURN";
        descending = c.op == "DESCEND";
        cruise = smooth && (stackLine(c.op) || descending || c.op=="HOME_LIFT" || c.op=="INWARD" ||
                            c.op=="ALIGN" || c.op=="HOME_MOVE");
        homeBlend = observation != nullptr;
        profileTimeScale = 1.;
        if (homeBlend) {
            require(stack9Session && cruise && c.op=="STACK_ACROSS" &&
                    sameOrientation(from,*observation,arrivalDeg),"task_home_rotation");
            rotation=turnToward(from,*observation);
            if (halfArc) for (double& value:rotation) value*=.5;
            turnBudgetUsed+=norm(rotation);
            require(turnBudgetUsed<=65*rad+1.e-12,"turn_budget");
        }
        stack9CommandSpeed = 0.;
        // Only long open-tool travel segments may use the faster ramp.
        // Loaded MOVE, approach/withdrawal microsteps and rotation stay slow.
        fastSegment = doubleTravel && !turning && norm(c.delta) >= .008-1e-9 &&
            (c.op == "ALIGN" || c.op == "HOME_MOVE" || c.op == "HOME_LIFT" ||
             descending || (c.op == "MOVE" && !descentFinished));
        // Preserve the original measured pivot across segments. Substituting
        // fresh noisy observations at each boundary would accumulate drift.
        if (turning) {
            if (c.op == "TURN") {
                require(!turnsLocked, "turn_phase_finished");
                if (!trace.firstTurn) trace.firstTurn = c.seq;
                trace.add("TURN_BEGIN",c.seq,s,demand,flangeDemand);
            }
            rotation = c.delta;
            const double angle = norm(rotation);
            turnBudgetUsed += angle;
            require(turnBudgetUsed <= 65*rad+1e-12, "turn_budget");
            to = aboutFlange(from,c.op == "HOME_TURN" ? from : flangeFrom,rotation,1.);
            // The physical fingers extend beyond the TCP if no tool offset
            // is configured. Budget a 300 mm lever even with an identity TCP.
            const double arc = angle*std::max(.300,distance(from,flangeFrom));
            duration = std::max({.1, 1.5*angle/(2*rad), 1.5*arc/.005});
            require(duration <= 12., "tool_lever_limit");
        } else {
            if (!home.active()) turnsLocked = true;
            if (stackLine(c.op)) {
                for (int i=0; i<3; ++i) to[i]=c.delta[i];
            } else if (descending) {
                planLine(c,s,descentAxis,descentOrigin);
            } else if (c.op == "HOME_LIFT") {
                planLine(c,s,home.axis,home.origin);
            } else if (c.op == "ALIGN" || c.op == "INWARD" || c.op == "JOG") {
                // Windows projects these increments onto the surveyed table
                // plane. Accumulate on the last command, not the sagging TCP.
                for (int i = 0; i < 3; ++i) to[i] = from[i] + c.delta[i];
            } else {
                for (int i = 0; i < 3; ++i) to[i] = s.tcpPose[i] + c.delta[i];
                if (c.op == "HOME_MOVE")
                    require(distance(from,to) <= lineLimit(c.op,smooth)+.002+1e-9, "step_limit");
            }
            Vec flangeGoal = flangeFrom;
            if (homeBlend) {
                to=returnPoint(from,1.);
                flangeGoal=returnPoint(flangeFrom,1.);
            } else {
                for (int i=0; i<3; ++i) flangeGoal[i] += to[i]-from[i];
            }
            require(distance(flangeGoal,flange0) <= .600, "flange_envelope");
            const double nominalSpeed = fastSegment ? (stack9Session ? .020 : .010) :
                                                      (stack9Session ? .010 : .005);
            duration = std::max(.1, 1.5*distance(from,to)/nominalSpeed);
            if (cruise) {
                profile.plan(distance(from,to),descending || c.op=="HOME_LIFT" || c.op=="STACK_UP" ||
                             c.op=="STACK_DOWN",descending || c.op=="STACK_DOWN",stack9Session);
                duration = profile.duration;
                if (homeBlend) {
                    // Bound both angular speed and rotational lever speed just
                    // like a TCP turn. A very short leg may only slow down.
                    const double lever=std::max(.300,distance(from,flangeFrom));
                    const double seconds=norm(rotation)*std::max(1./(2.*rad),lever/.005);
                    if (profile.length>0.) {
                        const double stretch=std::max(1.,seconds*profile.speed/profile.length);
                        duration*=stretch;
                        profileTimeScale=1./stretch;
                    } else duration=std::max(.1,1.5*seconds);
                }
            }
        }
        checkBaseRadius(to);
        require(distance(to,tcp0) <= .600, "command_envelope");
        elapsed = 0;
        settled = 0;
        attitudeTrace.reset();
        firstReadOutside=false;
        outsideAtRest=0;
        seq = c.seq;
        last = Clock::now();
        const auto timeoutMargin = completion == "ROUTE_STEP"
            ? (turning ? routeTurningTimeoutMargin : routeStraightTimeoutMargin)
            : (turning ? 16s : 7s);
        deadline = last + timeoutMargin;
        if (cruise) deadline += std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(duration));
        sends = 0;
        maxGapMs = maxStepMm = 0.;
        pausedMs = maxReplyMs = 0.;
        challenges = 0;
    }
    bool tcpAligned(const flexiv::RobotStates& s) const {
        const bool precise = turning || homeBlend || operation=="INWARD" || operation=="JOG" || completion=="ROUTE_STEP";
        return sameOrientation(to,s.tcpPose,precise ? arrivalDeg : 1.);
    }
    template<class Authorize>
    void tick(Device& r, const flexiv::RobotStates& s, int sampleSeq, Authorize authorize,
              bool checkBoundary=false, const Vec* stackNominal=nullptr) {
        require(!waitingAtBoundary,"task_boundary_unsafe");
        const auto now = Clock::now();
        if (now >= deadline) {
            std::cout << "PK RESIDUAL seq=" << seq
                      << " tcp_mm=" << 1000*distance(s.tcpPose,to)
                      << " aligned=" << tcpAligned(s)
                      << " quiet=" << quiet(s) << " settled=" << settled
                      << " operation=" << completion
                      << " stage=" << (elapsed<duration ? "ramp" : "settle")
                      << " progress_s=" << elapsed << " planned_s=" << duration
                      << " sends=" << sends << " paused_ms=" << pausedMs << std::endl;
            throw std::runtime_error("movement_timeout");
        }
        require(now-last < 150ms, "movement_heartbeat");
        if (elapsed < duration) {
            // Never take a larger catch-up step after a delayed reply.
            const double maxDt = stack9Session && cruise ? .005 :
                                 smooth ? .015 : fastSegment ? .020 : .040;
            const auto proposed = std::min(duration, elapsed+
                std::min(maxDt, std::chrono::duration<double>(now-last).count()));
            const double u = proposed/duration;
            const auto point = cruise && !(homeBlend && profile.length==0.)
                ? profile.at(proposed==duration ? profile.duration : proposed*profileTimeScale)
                : Cruise::Point{u*u*(3-2*u),0.};
            const double scale = point.fraction;
            Vec next = from, nextFlange = flangeFrom;
            if (turning) {
                // V turns about the flange, HOME_TURN about the held TCP.
                // Rotate both poses about the same pivot so later turns see
                // the correct relocated flange and the tool offset is rigid.
                const Vec& pivot = operation == "HOME_TURN" ? from : flangeFrom;
                next = aboutFlange(from,pivot,rotation,scale);
                nextFlange = aboutFlange(flangeFrom,pivot,rotation,scale);
            } else if (homeBlend) {
                next=returnPoint(from,scale);
                nextFlange=returnPoint(flangeFrom,scale);
            } else {
                for (int i=0; i<3; ++i) {
                    next[i] += scale*(to[i]-from[i]);
                    nextFlange[i] += scale*(to[i]-from[i]);
                }
            }
            checkBaseRadius(next);
            require(distance(next,tcp0) <= .600 && distance(nextFlange,flange0) <= .600,
                    "trajectory_envelope");
            if (turning || homeBlend) require(sameOrientation(next,demand,.080001), "angular_ramp_limit");
            const double maxRampStep = stack9Session && cruise ? .000400001 : .000200001;
            const double rampStep = distance(next,demand);
            require(rampStep <= maxRampStep, "ramp_limit");
            // Recheck for an asynchronous stop immediately before the RDK
            // call. Never advance the profile clock while waiting for the host.
            if (!authorize()) return;
            require(Clock::now()-last < 150ms,"movement_heartbeat");
            r.sendCartesianMotionForce(next); // pure motion, default zero wrench
            elapsed = proposed;
            if (stack9Session && cruise) stack9CommandSpeed = point.speed*profileTimeScale;
            if (smooth) {
                const auto sent = Clock::now();
                if (!sends++) firstSend = sent;
                else maxGapMs = std::max(maxGapMs,
                    std::chrono::duration<double,std::milli>(sent-lastSend).count());
                lastSend = sent;
                maxStepMm = std::max(maxStepMm,1000.*rampStep);
            }
            // Publish the target only after the RDK call returns successfully.
            demand.swap(next);
            flangeDemand.swap(nextFlange);
            referenceSeq = sampleSeq;
            trace.sent = true;
            // s is the feedback read before this send, not its response.
                if (turning && seq == trace.firstTurn && trace.turnFrames <= 32)
                    trace.add("SENT",sampleSeq,s,demand,flangeDemand);
        } else {
            // Only synchronous feedback after the final send can qualify.
            // A moving tool still catching up with that send has not arrived.
            constexpr int arrivalFrames=4;
            const bool atRest=distance(s.tcpPose,to)<=tcpArrivalM && quiet(s);
            const bool nominalOk=!stackNominal || sameOrientation(s.tcpPose,*stackNominal,1.);
            outsideAtRest=atRest && !nominalOk ? outsideAtRest+1 : 0;
            if (stackNominal && outsideAtRest>=arrivalFrames) {
                trace.add("STACK_ORIENTATION_LIMIT",sampleSeq,s,demand,flangeDemand,
                          "after_exchange",referenceSeq,seq,*stackNominal);
                throw std::runtime_error("stack_home_orientation");
            }
            const bool atTarget=atRest && tcpAligned(s) && nominalOk && !firstReadOutside;
            settled=atTarget ? settled+1 : 0;
            if (settled >= arrivalFrames) {
                if (smooth && sends > 1) {
                    const double seconds = std::chrono::duration<double>(lastSend-firstSend).count();
                    std::cout << std::setprecision(7) << "PK RATE seq=" << seq << " op=" << operation
                              << " sends=" << sends << " hz=" << (sends-1)/seconds
                              << " max_gap_ms=" << maxGapMs << " max_step_mm=" << maxStepMm
                              << " seconds=" << seconds;
                    if (stack9Session && cruise)
                        std::cout << " peak_mm_s=" << profile.speed*profileTimeScale*1000. << " planned_s=" << duration
                                  << " ramp_s=" << profile.ramp/profileTimeScale
                                  << " clock=guest_5ms heartbeats=" << challenges
                                  << " max_reply_ms=" << maxReplyMs << " paused_ms=" << pausedMs;
                    std::cout << std::endl;
                }
                if (descending) trace.add("DESCEND_DONE",seq,s,demand,flangeDemand);
                if (operation == "ALIGN") trace.add("ALIGN_DONE",seq,s,demand,flangeDemand);
                if (home.active()) trace.add("HOME_STEP_DONE",seq,s,demand,flangeDemand);
                if (checkBoundary) {
                    // Hold the original request open. A stationary window
                    // must complete before another leg or acknowledgement.
                    waitingAtBoundary=true;
                } else {
                    done(seq,completion);
                    seq = 0;
                }
            }
        }
        last = now;
    }
};

// Extra ordering constraints for CYCLE. The guest never self-advances or
// queues a movement. An IO acknowledgement is not a jaw or load sensor.
struct ThreePick {
    int number = 0, loadedMoves = 0;
    Vec referenceHome, closePose;
    Clock::time_point settleUntil{};

    void checkHome(const Vec& tcp) const {
        // The host checks each pose against the saved Home (2 mm, 0.35 deg).
        // Two such measurements may differ by the sum of their tolerances.
        require(!referenceHome.empty() && distance(tcp,referenceHome) <= .004 &&
                sameOrientation(tcp,referenceHome,.7), "cycle_home_mismatch");
    }
    void finishHome(const Motion& m, const Vec& tcp) {
        if (!m.home.returning) {
            require(referenceHome.empty(), "cycle_home_repeated");
            referenceHome = tcp;
        } else {
            require(!m.home.axis.empty(), "cycle_withdraw_first");
            checkHome(tcp);
        }
    }
    void next(Motion& m, const Vec& tcp, bool opened) {
        require(number && number < 3 && m.home.phase == Home::Phase::Complete &&
                m.descentFinished && opened && loadedMoves == 2, "cycle_next_unavailable");
        checkHome(tcp);
        ++number;
        loadedMoves = 0;
        closePose.clear();
        // The previous return is this pick's starting Home. Do not re-arm
        // POWER or change the held command, initial envelope or turn budget.
        m.home = Home{};
        m.home.initialUsed = true;
        m.turnsLocked = m.descending = m.turning = m.descentFinished = false;
        m.descentAxis.clear();
        m.descentOrigin.clear();
    }
    static void alongLine(const Vec& delta, const Vec& axis, double sign) {
        const auto length = norm(delta);
        for (int i=0; i<3; ++i)
            require(std::abs(delta[i]/length - sign*axis[i]) <= 1e-5, "cycle_vertical_only");
    }
    double rise(const Motion& m, const Vec& tcp) const {
        double height = 0.;
        for (int i=0; i<3; ++i)
            height += (closePose[i]-tcp[i])*m.descentAxis[i];
        return height;
    }
    void checkMotion(const Request& c, const Motion& m, const Vec& tcp, bool opened) {
        require(!referenceHome.empty(), "cycle_home_first");
        if (!m.descentFinished) return;
        require(!opened && c.op == "MOVE" && loadedMoves < 2, "cycle_loaded_order");
        const auto delta = norm(c.delta);
        const auto height = rise(m,tcp);
        alongLine(c.delta,m.descentAxis,loadedMoves ? 1. : -1.);
        if (!loadedMoves) {
            require(std::abs(delta-.006) <= 1e-8 && std::abs(height) <= .0015, "cycle_lift_invalid");
        } else {
            require(height >= .004 && height <= .008 &&
                    std::abs(height-delta) <= .0015, "cycle_return_invalid");
        }
        ++loadedMoves;
    }
    void checkIO(const Request& c, const Motion& m, const Vec& tcp, bool initialized) {
        if (c.op == "CLOSE") {
            require(!referenceHome.empty() && !m.descentAxis.empty() && !m.descentFinished,
                    "cycle_descent_first");
            closePose = tcp;
        } else if (c.op == "OPEN" && initialized) {
            require(loadedMoves == 2 && std::abs(rise(m,tcp)) <= .0015, "cycle_return_first");
        }
    }
};

static bool inwardEntry(const Vec& tcp, const Vec& flange, bool sampling=false);
static void checkRecoveryState(const flexiv::RobotStates& state);

// RDK 0.8 setMode is synchronous. Never call back into that device from a
// second thread. The host can latch STOP at any time, including during setMode.
static void startMode(Device& r, int& seq, const Request& start, Motion& motion, bool inward,
                      WrenchLog& log, const Vec* routeOrigin, bool restoring, bool verifyArm) {
    std::cout << "PK SWITCH " << start.seq << std::endl;
    require(bool(std::cout), "state_channel_closed");
    const auto began = Clock::now();
    const auto limit = began + 5s;
    fresh(start,limit);
    modeHistory.modeRequestAt = Clock::now();
    r.setMode(flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE);
    const auto returned = Clock::now();
    modeHistory.modeReturnAt = returned;
    const auto elapsed = returned-began;
    std::cout << "PK MODE_MS " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count()
              << std::endl;
    require(elapsed < 5s, "mode_switch_timeout");
    // An immediate mode switch also needs a new optical observation.
    std::this_thread::sleep_until(began+33ms);
    // No queued command is valid across a blocking call. Stop on pending
    // input, signal or closed pipe, before acknowledging or continuing.
    pollfd fd{STDIN_FILENO,POLLIN,0};
    if (cancelled || poll(&fd,1,0) != 0) throw Stop{};
    const auto end = Clock::now()+2s;
    auto readSwitch = [&](int sampleSeq, const char* phase) {
        auto state = sample(r,Stage::Active,log,sampleSeq,phase);
        motion.trace.add("SWITCH_SAMPLE",sampleSeq,state);
        motion.checkSwitch(state);
        if (restoring) checkRecoveryState(state);
        if (routeOrigin) checkBaseRadius(state.tcpPose);
        return state;
    };
    auto finishStart = [&]() {
        done(start.seq,"START");
        // setMode was blocking. Pace the first ACTIVE state from the last
        // STARTING reply, not the outer loop's now-expired deadline.
        std::this_thread::sleep_for(33ms);
    };
    if (verifyArm) {
        // One 10-pair window. Keep the final three STARTING handshakes and
        // their route guards, but a transient before lock invalidates all ten.
        // Never reset the pre-switch bounds, authorization or absolute deadline.
        require(routeOrigin && !restoring && !inward,"invalid_station_start");
        constexpr int settlePairs=7, totalPairs=settlePairs+3;
        HomeStandstill settled;
        Vec firstFlange;
        int pairs=0;
        bool resetHost=false;
        Clock::time_point begin{},last{};
        for (;;) {
            const auto cycle=Clock::now();
            require(cycle<end,"route_settle_timeout");
            const bool confirming=pairs>=settlePairs;
            const auto before=readSwitch(seq+1,confirming ? "start_before" : "route_settle_before");
            valid(before.q,7);
            if (confirming) requireRoutePose(before.tcpPose,*routeOrigin);
            if (settled.empty() && quiet(before)) settled.capture(before);
            const bool accept=!resetHost && (!pairs || cycle-last<=120ms) && settled.matches(before);
            const auto phase=!accept ? "WAIT_STABLE" : confirming ? "STARTING" : "SETTLING";
            const auto wait=exchange(log,++seq,phase,before.flangePose);
            require(wait.op=="PONG",confirming && accept ? "starting_requires_pong" : "settling_requires_pong");
            require(Clock::now()<end,"route_settle_timeout");
            fresh(wait,end);
            const auto after=readSwitch(seq,confirming ? "start_after" : "route_settle_after");
            valid(after.q,7);
            if (confirming) requireRoutePose(after.tcpPose,*routeOrigin);
            if (pairs==settlePairs) firstFlange=before.flangePose;
            const bool pairOk=accept && settled.matches(after) && Clock::now()-cycle<=120ms;
            // The host also verifies the locked flange against STARTING #1.
            const bool finalMatch=pairs!=totalPairs-1 ||
                (distance(firstFlange,after.flangePose)<=Motion::startStabilityM &&
                 sameOrientation(firstFlange,after.flangePose,Motion::arrivalDeg));
            if (pairOk && finalMatch) {
                if (!pairs) begin=cycle;
                last=cycle;
                ++pairs;
                resetHost=false;
                if (pairs==settlePairs) require(last-begin>=150ms,"route_settle_timeout");
                if (pairs==totalPairs) {
                    require(Clock::now()<end,"route_settle_timeout");
                    fresh(wait,end);
                    motion.lockReference(after,start.seq,seq,true);
                    fresh(wait,end);
                    return finishStart();
                }
            } else {
                // On after-read drift the host counted this pair. Retract
                // that provisional result before sending any new sample.
                resetHost=accept;
                pairs=0;
                settled=HomeStandstill{};
                firstFlange.clear();
            }
            std::this_thread::sleep_until(cycle+33ms);
        }
    }
    // Other sessions retain their independent stationary/start handshakes.
    Vec firstTcp, firstFlange;
    auto stationary = [&](int sampleSeq, const char* phase) {
        auto state=readSwitch(sampleSeq,phase);
        require(quiet(state),"not_stationary");
        if (firstTcp.empty()) {
            firstTcp = state.tcpPose;
            firstFlange = state.flangePose;
        }
        require(distance(firstTcp,state.tcpPose) <= Motion::startStabilityM &&
                distance(firstFlange,state.flangePose) <= Motion::startStabilityM &&
                sameOrientation(firstTcp,state.tcpPose,Motion::arrivalDeg) &&
                sameOrientation(firstFlange,state.flangePose,Motion::arrivalDeg),
                "unstable_start_reference");
        return state;
    };
    if (routeOrigin) {
        const auto begin = Clock::now();
        for (int i=0; i<7; ++i) {
            const auto cycle = Clock::now();
            const auto before = stationary(seq+1,"route_settle_before");
            const auto wait = exchange(log,++seq,"SETTLING",before.flangePose);
            require(wait.op=="PONG","settling_requires_pong");
            fresh(wait,end);
            stationary(seq,"route_settle_after");
            fresh(wait,end);
            std::this_thread::sleep_until(cycle+33ms);
        }
        require(Clock::now()-begin>=150ms && Clock::now()<end,"route_settle_timeout");
    }
    // An out-of-band first angle can only cause monitored waiting, never
    // movement. Do not restart the window or reset switch stability baselines.
    const auto settleDeadline = Clock::now()+1s;
    for (int i = 0; i < 3; ) {
        const auto cycle = Clock::now();
        const auto before = stationary(seq+1,"start_before");
        if (routeOrigin && !restoring) requireRoutePose(before.tcpPose,*routeOrigin);
        if (inward && !inwardEntry(before.tcpPose,before.flangePose,i==0)) {
            require(distance(before.tcpPose,motion.tcp0)<=Motion::startStabilityM &&
                    sameOrientation(before.tcpPose,motion.tcp0,Motion::arrivalDeg),"inward_switch_drift");
            require(cycle < settleDeadline, "inward_home_angle_not_settled");
            const auto wait = exchange(log,++seq,"SETTLING",before.flangePose);
            require(wait.op=="PONG","settling_requires_pong");
            fresh(wait,settleDeadline);
            std::this_thread::sleep_until(cycle+33ms);
            continue;
        }
        if (inward && i==0) require(cycle < settleDeadline,"inward_home_angle_not_settled");
        const auto heartbeat = exchange(log,++seq,"STARTING",before.flangePose);
        require(heartbeat.op == "PONG", "starting_requires_pong");
        fresh(heartbeat,end);
        const auto after = stationary(seq,"start_after");
        if (routeOrigin && !restoring) requireRoutePose(after.tcpPose,*routeOrigin);
        if (inward) inwardEntry(after.tcpPose,after.flangePose);
        fresh(heartbeat,end);
        if (++i < 3) {
            std::this_thread::sleep_until(cycle+33ms);
        } else {
            motion.lockReference(after,start.seq,seq,false);
            fresh(heartbeat,end);
        }
    }
    finishStart();
}

// Keep the failure that led to stop() separate from the result of stop().
// Error text may contain quotes, control characters or embedded newlines.
static void writeJsonText(std::string_view text) {
    constexpr char hex[]="0123456789abcdef";
    std::cout << '"';
    for (unsigned char ch : text) {
        if (ch=='"' || ch=='\\') std::cout << '\\' << ch;
        else if (ch<32 || ch==127) std::cout << "\\u00" << hex[ch>>4] << hex[ch&15];
        else std::cout << ch;
    }
    std::cout << '"';
}
struct StopDiagnostic {
    const char* phase="precheck";
    const char* outcome=nullptr;
    const char* exceptionType=nullptr;
    std::string error;
    int polls=0, idleStreak=0;
    bool returned=false;
    double elapsedMs=0.;
    std::optional<double> stopMs;
    ControllerStatus after;

    // A best-effort post-failure read never grants a stop receipt. No new
    // command, mode switch, waiting for readiness or second stop attempt.
    void observeFailure(Device& r) noexcept {
        const auto deadline=Clock::now()+10ms;
        try {
            after.connected=r.isConnected();
            if (!*after.connected) return;
            if (Clock::now()<deadline) after.stopped=r.isStopped();
            if (Clock::now()<deadline) after.busy=r.isBusy();
            if (Clock::now()<deadline) after.fault=r.isFault();
            if (Clock::now()<deadline) after.mode=r.getMode();
        } catch (...) { /* Leave unavailable fields null. */ }
    }
    void flush(int seq) const {
        if (!outcome) return;
        std::cout << std::setprecision(12) << "PK TRACE {\"event\":\"STOP_DIAGNOSTIC\",\"seq\":" << seq
                  << ",\"outcome\":\"" << outcome << "\",\"phase\":\"" << phase
                  << "\",\"elapsed_ms\":" << elapsedMs << ",\"stop_returned\":" << jsonBool(returned)
                  << ",\"polls\":" << polls << ",\"idle_streak\":" << idleStreak << ",\"stop_ms\":";
        if (stopMs) std::cout << *stopMs; else std::cout << "null";
        std::cout << ",\"exception_type\":";
        if (exceptionType) writeJsonText(exceptionType); else std::cout << "null";
        std::cout << ",\"error\":";
        writeJsonText(error);
        std::cout << ",\"post_status\":{";
        diagnosticStatus(after);
        std::cout << "}}" << std::endl;
    }
};

static bool finish(Device& r, ControllerStopSnapshot& snapshot, StopDiagnostic& result) {
    const auto start=Clock::now();
    using Ms=std::chrono::duration<double,std::milli>;
    auto failed=[&](const char* outcome, const char* error, const char* type=nullptr) {
        const auto now=Clock::now();
        result.elapsedMs=Ms(now-start).count();
        if (snapshot.stopCallAt && !result.returned) result.stopMs=Ms(now-*snapshot.stopCallAt).count();
        result.outcome=outcome;
        result.error=error;
        result.exceptionType=type;
        if (result.after.connected.value_or(true)) result.observeFailure(r);
        return false;
    };
    try {
        if (!r.isConnected()) {
            result.after.connected=false;
            return failed("disconnected","Disconnected before stop");
        }
        result.phase="stop";
        snapshot.stopCallAt = Clock::now();
        r.stop();
        result.returned=true;
        result.stopMs=Ms(Clock::now()-*snapshot.stopCallAt).count();
        result.phase="poll";
        const auto until = Clock::now()+5s;
        while (Clock::now() < until) {
            std::this_thread::sleep_for(50ms);
            ++result.polls;
            if (!r.isConnected()) {
                result.after.connected=false;
                return failed("disconnected","Disconnected during stop confirmation");
            }
            result.idleStreak=idle(r) ? result.idleStreak+1 : 0;
            if (result.idleStreak >= 4) return true;
        }
        return failed("timeout","No four consecutive idle and stopped samples within 5 s");
    } catch (const flexiv::ExecutionException& e) {
        return failed("exception",e.what(),"flexiv::ExecutionException");
    } catch (const flexiv::Exception& e) {
        return failed("exception",e.what(),"flexiv::Exception");
    } catch (const std::exception& e) {
        return failed("exception",e.what(),"std::exception");
    } catch (...) {
        return failed("unknown_exception","Non-standard exception");
    }
}
// Dedicated station01 session. Only a direction derived from the measured
// post-switch TCP is allowed. No user-supplied vector, gripper IO or return leg.
static const Vec stationHome{.6985918879508972,-.04050702229142189,.10345160961151123,
                          .0007662099877919922,.4113519899581298,.911473835443835,.002097756193219379};
// Original route references for standalone commands only, in base (RDK wxyz).
static const Vec stack9HomePose{.6984051861958523,-.04069468507627347,.14548415909660953,
                              stationHome[3],stationHome[4],stationHome[5],stationHome[6]};
static const Vec stationAbove{.31549361153546696,-.2919904885344351,.14266136790970832};
// V13 persistent Stack9 only. The station01 two-panel survey fixes both
// startup travel and observation at base Z=160 mm. Task travel follows
// the surveyed plane through observation Home, not a forced base-Z line.
static constexpr double surveyEntryZ = .160;
static const Vec surveyWork{stack9HomePose[0],stack9HomePose[1],surveyEntryZ,
                            stack9HomePose[3],stack9HomePose[4],stack9HomePose[5],stack9HomePose[6]};
static const Vec stack9Observation{stationAbove[0],stationAbove[1],surveyEntryZ,
                                   stack9HomePose[3],stack9HomePose[4],stack9HomePose[5],stack9HomePose[6]};
// Operator-designated, stationary configured TCP from rizon-park.json (RDK wxyz).
static const Vec stationPark = [] {
    Vec p{.3155626654624939,-.29192107915878296,.12711511552333832,
          -.009361864067614079,.47663992643356323,.8789818286895752,-.010846938006579876};
    pose(p);
    return p;
}();
static bool inwardEntry(const Vec& tcp, const Vec& flange, bool sampling) {
    const Vec& home = stationHome;
    const bool angleOk=sameOrientation(tcp,home,.35);
    require(distance(tcp,home)<=.002 && (sampling || angleOk),"inward_not_at_home");
    require(stationTool(tcp,flange),"inward_wrong_tool");
    return angleOk;
}
// The guest owns the one permitted destination. No host-supplied waypoints.
static void checkLineStart(const flexiv::RobotStates& s, const Vec& goal) {
    require(stationTool(s.tcpPose,s.flangePose),"entry_wrong_tool");
    checkEntryEnvelope(s.tcpPose,goal);
}
static Vec turnToward(const Vec& p, const Vec& h) {
    // Quaternion of the destination times inverse(current), shortest rotation in BASE.
    const double w=h[3]*p[3]+h[4]*p[4]+h[5]*p[5]+h[6]*p[6];
    Vec v{p[3]*h[4]-h[3]*p[4]-h[5]*p[6]+h[6]*p[5],
          p[3]*h[5]-h[3]*p[5]-h[6]*p[4]+h[4]*p[6],
          p[3]*h[6]-h[3]*p[6]-h[4]*p[5]+h[5]*p[4]};
    const double n=norm(v);
    if (n>0.) {
        const double step=std::min(2.95*rad,2*std::atan2(n,std::abs(w)));
        for (auto& x:v) x*=std::copysign(step,w)/n;
    }
    return v;
}
static void checkParkStart(const Vec& tcp, const Vec& flange, const char* stage) {
    require(stationTool(tcp,flange),"park_wrong_tool");
    const double positionError=distance(tcp,stationHome);
    if (positionError<=Motion::tcpArrivalM && sameOrientation(tcp,stationHome,.35))
        return;
    const double angle=2.*std::acos(std::min(1.,orientationCosHalf(tcp,stationHome)))/rad;
    std::cout << std::setprecision(17) << "PK PARK_START_ERROR stage=" << stage
              << " frame=rizon_base tcp_m_xyzw=";
    writePose(tcp);
    std::cout << " position_error_mm=" << 1000.*positionError << " rotation_error_deg=" << angle
              << " position_limit_mm=" << 1000.*Motion::tcpArrivalM << " rotation_limit_deg=0.35" << std::endl;
    throw std::runtime_error("park_not_at_home");
}
static bool atRouteStart(const Vec& tcp, const Vec& origin) {
    const bool atHome = &origin==&stationPark || &origin==&stack9Observation;
    return distance(tcp,origin)<=Motion::tcpArrivalM &&
           sameOrientation(tcp,origin,atHome ? Motion::arrivalDeg : .35);
}
static void requireRoutePose(const Vec& tcp, const Vec& origin) {
    checkBaseRadius(tcp);
    require(atRouteStart(tcp,origin),"route_start_mismatch");
}

// A standalone, empty-tool correction about the taught stationPark only.
// These are containment limits for this one operation, never arrival limits.
static void checkRecoveryPose(const Vec& tcp, const Vec& flange) {
    checkBaseRadius(tcp);
    require(stationTool(tcp,flange),"route_wrong_tool");
    require(distance(tcp,stationPark)<=.003 && sameOrientation(tcp,stationPark,.5),
            "recovery_outside_home");
}
static void checkRecoveryState(const flexiv::RobotStates& state) {
    checkRecoveryPose(state.tcpPose,state.flangePose);
    static const Vec parkQ{-.3322055936,-.08435617387,-.1432872564,2.410829067,
                           -.01855230145,.8863275051,.530290544};
    valid(state.q,7);
    for (size_t i=0; i<7; ++i)
        require(std::abs(state.q[i]-parkQ[i])<=2.*rad,"recovery_joint_mismatch");
}

// A request names no endpoint. This is a finite list computed once, on the
// guest, from the locked TCP and the same preflight entry throughout.
struct StationRoute {
    struct Step { std::string kind; Vec goal, rotation; };
    explicit StationRoute(bool persistent) : home(persistent ? &stack9Observation : &stationPark) {}
    const Vec* home;
    const Vec& workPose() const { return home==&stack9Observation ? surveyWork : stack9HomePose; }
    const Vec* origin = nullptr;
    Vec measuredStart;
    // Fixed for the whole first START. Never accept a host-provided waypoint
    // or switch between a direct return and the work corridor after enable.
    const Vec* firstGoal = nullptr;
    // An unlisted start is pinned to its own synchronized sample until
    // switching. Neither that sample nor the old records are waypoints.
    const ReviewedPosture* posture=nullptr;
    std::optional<ReviewedPosture> measuredAnchor;
    bool split=false, directOpen=false;
    size_t secondTurnGroup=0;
    bool restoring = false;
    std::vector<Step> steps;
    size_t next = 0;

    bool segmentedEntry() const {
        // Only the initial measured start of a persistent Stack9 batch.
        // select() sets firstGoal before it pins the measured origin.
        return home==&stack9Observation && firstGoal!=nullptr;
    }

    Vec turnMidpoint(const Vec& tcp) const {
        Vec mid=*home;
        double dot=0.;
        for (size_t i=3;i<7;++i) dot+=tcp[i]*mid[i];
        for (size_t i=3;i<7;++i) mid[i]=tcp[i]+(dot<0. ? -mid[i] : mid[i]);
        const double n=std::hypot(mid[3],norm(mid,4));
        require(n>1.,"route_turn_limit");
        for (size_t i=3;i<7;++i) mid[i]/=n;
        checkEntryEnvelope(tcp,mid);
        checkEntryEnvelope(mid,*home);
        return mid;
    }

    void checkMeasured(const Vec& tcp) const {
        const Vec& work = workPose();
        const double toHome=distance(tcp,*home);
        require(firstGoal && (segmentedEntry() || toHome<=.600) &&
                (toHome>maxHomeLegM)==(firstGoal==&work),
                "entry_outside_overhead_envelope");
        if (split) {
            checkSplitEnvelope(tcp,*home);
            require(!sameOrientation(tcp,*home,homeGroupDeg+angleRoundoffDeg),
                    "entry_turn_class_changed");
        } else checkEntryEnvelope(tcp,*firstGoal);
        if (firstGoal==&work) {
            Vec via=tcp;
            via[0]=work[0];
            via[1]=work[1];
            via[2]=std::max(tcp[2],work[2]);
            checkBaseRadius(via);
            checkEntryEnvelope(via,*home);
        }
    }

    void select(const flexiv::RobotStates& s, bool workEntry, bool initial, bool measuredUnlessHome=false) {
        const Vec& work = workPose();
        require(quiet(s),"not_stationary");
        if (restoring) {
            require(!workEntry,"route_only");
            checkRecoveryState(s);
            require(!atRouteStart(s.tcpPose,stationPark),"recovery_already_home");
            origin=&stationPark;
            return;
        }
        if (workEntry || atRouteStart(s.tcpPose,*home))
            origin=home;
        else if (!measuredUnlessHome && atRouteStart(s.tcpPose,work))
            origin=&work;
        else if (!initial || (!measuredUnlessHome && atRouteStart(s.tcpPose,stationHome)))
            origin=&stationHome;
        else {
            // First human-authorized return only. Pin the actual start once;
            // subsequent feedback must not move this reference.
            firstGoal=distance(s.tcpPose,*home)>maxHomeLegM ? &work : home;
            directOpen=measuredUnlessHome && segmentedEntry() && firstGoal==home;
            if (directOpen && !sameOrientation(s.tcpPose,*home,homeGroupDeg+angleRoundoffDeg)) {
                checkSplitEnvelope(s.tcpPose,*home);
                split=true;
                posture=matchRecordedStart(s);
                if (!posture) measuredAnchor=ReviewedPosture{s.tcpPose,s.q};
            }
            checkMeasured(s.tcpPose);
            measuredStart=s.tcpPose;
            origin=&measuredStart;
        }
        requireRoutePose(s.tcpPose,*origin);
    }

    void plan(const Motion& motion, bool workEntry) {
        const Vec& work = workPose();
        const Vec& above = home==&stack9Observation ? stack9Observation : stationAbove;
        require(origin && steps.empty(),"route_already_planned");
        if (restoring) {
            require(!workEntry && origin==&stationPark,"route_only");
            checkRecoveryPose(motion.demand,motion.flangeDemand);
        } else requireRoutePose(motion.demand,*origin);
        const Vec& goal = workEntry ? work : *home;
        Vec p = motion.demand;
        auto line = [&](const std::string& kind, const Vec& xyz) {
            const double dz=xyz[2]-p[2], xy=std::hypot(xyz[0]-p[0],xyz[1]-p[1]);
            if (origin==&measuredStart)
                require(distance(xyz,p)<=maxHomeLegM,"entry_outside_overhead_envelope");
            if (kind=="VIA_WORK") {
                require(firstGoal==&work && std::abs(dz)<=1e-9 &&
                        xyz[0]==work[0] && xyz[1]==work[1],"route_invalid_via");
            } else if (kind=="ACROSS") {
                require(std::abs(dz)<=Motion::tcpArrivalM+xy*.09,"route_transit_plane");
            } else {
                require(xy<=Motion::tcpArrivalM+std::abs(dz)*.09,"route_vertical_only");
                require(kind=="UP" ? dz>0. : dz<0.,"route_vertical_direction");
            }
            // For a segmented start, the previous planned waypoint is the
            // planning reference. Execution uses the settled measured pair.
            require(distance(xyz,segmentedEntry() ? p : motion.tcp0)<=.600,"command_envelope");
            std::copy_n(xyz.begin(),3,p.begin());
            checkBaseRadius(p);
            steps.push_back({kind,p,{}});
        };
        if (restoring) {
            if (!atRouteStart(p,stationPark)) {
                // No host-supplied poses. The entire segment is inside the
                // start ball, then the tool rotates about the taught TCP.
                if (distance(p,goal)>1e-9) {
                    std::copy_n(goal.begin(),3,p.begin());
                    steps.push_back({"CENTER",p,{}});
                }
                const Vec turn=turnToward(p,goal);
                require(norm(turn)<=.5*rad+1e-12,"recovery_outside_home");
                if (norm(turn)>=1e-9) {
                    p=aboutFlange(p,p,turn,1.);
                    steps.push_back({"TURN",p,turn});
                }
            }
        } else if (workEntry || origin!=home) {
            const bool direct=home==&stack9Observation && origin!=&measuredStart;
            if (origin==&measuredStart) {
                require(!workEntry,"route_only");
                checkMeasured(p);
                // Hold the measured orientation, never descend during transit.
                if (p[2]<work[2]-1e-9)
                    line("UP",Vec{p[0],p[1],work[2]});
                if (firstGoal==&work)
                    line("VIA_WORK",Vec{work[0],work[1],p[2]});
                if (std::hypot(p[0]-above[0],p[1]-above[1])>1e-9)
                    line("ACROSS",Vec{above[0],above[1],p[2]});
            } else {
                if (workEntry && !direct) line("UP",above);
                else if (origin==&stationHome) line("UP",work);
                line("ACROSS",workEntry ? work : above);
            }
            // ACROSS retains the actual locked orientation. No turn or
            // quaternion reset on a normal V3 crossing. A work-point resume
            // may start within .35 deg but outside the .25 deg Home limit.
            const bool align=!direct || !sameOrientation(p,goal,Motion::arrivalDeg);
            auto turnGroup=[&](const Vec& target) {
                for (int i=0;;++i) {
                    const Vec turn = turnToward(p,target);
                    if (norm(turn)<1e-9) break;
                    // 5 x 2.95 = 14.75. At most one 0.25 degree remainder.
                    require(i<(directOpen ? 6 : 5) &&
                            norm(turn)<=(i==5 ? .25 : 2.95)*rad+1e-11,"route_turn_limit");
                    p=aboutFlange(p,p,turn,1.);
                    steps.push_back({"TURN",p,turn});
                }
            };
            if (split) {
                require(align && !workEntry && origin==&measuredStart && directOpen &&
                        std::hypot(p[0]-goal[0],p[1]-goal[1])<=1e-9 && p[2]>=goal[2]-1e-9,
                        "route_turn_limit");
                turnGroup(turnMidpoint(p));
                secondTurnGroup=steps.size();
            }
            if (align) turnGroup(goal);
            // Equal-height V13 entry has no descent. Keep DOWN from a
            // higher measured start, and keep the independent LOCK checks.
            if (!workEntry && !direct && std::abs(p[2]-goal[2])>1e-9) line("DOWN",goal);
        }
        // LOCK verifies the measured destination. Even the zero-travel
        // Home case uses a fresh request and never sends a correction.
        steps.push_back({"LOCK",goal,{}});
        for (size_t i=0;i<steps.size();++i) {
            std::cout << std::setprecision(17) << "PK ROUTE " << i+1 << ' ' << steps.size()
                      << ' ' << steps[i].kind << ' ';
            writePose(steps[i].goal);
            std::cout << std::endl;
        }
        require(bool(std::cout),"output_closed");
    }

    void advance(const Request& c, const flexiv::RobotStates& s, Motion& motion) {
        require(!motion.seq && quiet(s) && next<steps.size(),"route_step_unavailable");
        // First entry only. An ordinary ROUTE_STEP cannot start the arm
        // while the host is checking a new post-switch reference.
        if (!next && !motion.armReview.empty())
            require(c.armReviewSeq==motion.referenceSeq && c.seq-motion.referenceSeq>=2,
                    "missing_entry_review");
        else require(!c.armReviewSeq,"unexpected_entry_review");
        if (restoring) checkRecoveryState(s);
        else if (!next) {
            requireRoutePose(s.tcpPose,*origin);
            if (split) require(!motion.armReview.empty(),"missing_entry_review");
            if (!motion.armReview.empty()) {
                require(Clock::now()<motion.reviewDeadline,"entry_review_timeout");
                require(motion.armReview.matches(s),"entry_review_drift");
            }
        }
        require(distance(s.tcpPose,motion.demand)<=Motion::tcpArrivalM &&
                sameOrientation(s.tcpPose,motion.demand,Motion::arrivalDeg),"route_waypoint_mismatch");
        if (split && next==secondTurnGroup) checkEntryEnvelope(s.tcpPose,*home);
        const auto& step=steps[next++];
        if (step.kind=="LOCK") {
            require(distance(s.tcpPose,step.goal)<=Motion::tcpArrivalM &&
                    sameOrientation(s.tcpPose,step.goal,Motion::arrivalDeg),"route_not_reached");
            done(c.seq,c.op);
            return;
        }
        Request segment=c;
        if (step.kind=="TURN") {
            segment.op="HOME_TURN";
            segment.delta=step.rotation;
        } else {
            segment.op=((restoring && step.kind=="CENTER") || step.kind=="VIA_WORK")
                       ? "STACK_ACROSS" : "STACK_"+step.kind;
            require(stackLine(segment.op),"invalid_route_segment");
            segment.delta.assign(step.goal.begin(),step.goal.begin()+3);
        }
        motion.begin(segment,s);
        require(distance(motion.to,step.goal)<=1e-9 &&
                sameOrientation(motion.to,step.goal,.00001),"route_plan_changed");
        motion.completion=c.op;
    }
};

// A complete task owns one NRT interval. JOINs at the camera-clear Home
// never command a translation. The last demanded TCP/flange pair persists.
enum class NextSegment { Home, Entry, Work, Task, ResumeTask, OpenAtHome, End };
enum class TaskPhase { None, Entry, Work, Return };

struct WorkBoundary {
    int frames=0;
    Clock::time_point first{}, last{};
    Vec tcp, flange;

    void observe(const flexiv::RobotStates& s, bool before, const Vec* waypoint=nullptr,
                 Clock::duration spanLimit=1s) {
        require(quiet(s),"not_stationary");
        if (waypoint) {
            require(distance(s.tcpPose,*waypoint)<=Motion::tcpArrivalM &&
                    sameOrientation(s.tcpPose,*waypoint),"route_waypoint_mismatch");
        } else requireRoutePose(s.tcpPose,stack9Observation);
        valid(s.q,7);
        const auto now=Clock::now();
        if (!frames) {
            require(before,"task_boundary_unsafe");
            first=now;
            tcp=s.tcpPose;
            flange=s.flangePose;
        }
        if (before) ++frames;
        require((frames==1 || now-last<=120ms) && now-first<=spanLimit &&
                distance(tcp,s.tcpPose)<=Motion::startStabilityM &&
                distance(flange,s.flangePose)<=Motion::startStabilityM &&
                sameOrientation(tcp,s.tcpPose,Motion::arrivalDeg) &&
                sameOrientation(flange,s.flangePose,Motion::arrivalDeg),"unstable_task_boundary");
        last=now;
    }
    bool ready() const { return frames>=10 && last-first>=150ms; }
};

// V4 long traverses have one fixed, collinear midpoint. A midpoint can
// never be supplied by the host, revised in motion or chained recursively.
// Keep 10 mm of planning reserve inside the independent 600 mm TCP and
// flange envelopes. Motion still enforces both limits on every sample.
struct TaskLegs {
    static constexpr double limitM=.590;
    std::optional<Request> second;
    bool secondToHome=false;
    WorkBoundary stopped;

    Request first(const Request& request, const Motion& motion, bool returning) {
        require(!second && !motion.waitingAtBoundary,"task_boundary_unsafe");
        Request leg=request;
        if (returning) std::copy_n(stack9Observation.begin(),3,leg.delta.begin());
        if (request.op=="STACK_ACROSS" && distance(motion.demand,leg.delta)>limitM) {
            require(distance(motion.demand,leg.delta)<=2*limitM,"stack_segment_envelope");
            second=leg;
            secondToHome=returning;
            for (int i=0;i<3;++i) leg.delta[i]=(motion.demand[i]+leg.delta[i])*.5;
        }
        return leg;
    }

    bool needsCheck(size_t accepted) const {
        // One-based acknowledgement order: above pick, after pick, above
        // release, after release. Final arrival is checked by JOIN_HOME.
        return second || accepted==4 || accepted==7 || accepted==8 || accepted==11;
    }

    void advance(Motion& m, const flexiv::RobotStates& s, int sampleSeq, bool entry=false) {
        require(m.seq && m.waitingAtBoundary,"task_boundary_unsafe");
        if (entry) require(!second && m.completion=="ROUTE_STEP","route_step_unavailable");
        if (!stopped.ready()) return;
        // The same stationary sample passed readChecked and stopped.observe.
        require(distance(s.tcpPose,m.demand)<=Motion::tcpArrivalM &&
                sameOrientation(s.tcpPose,m.demand,Motion::arrivalDeg),"route_waypoint_mismatch");
        const char* event=entry ? "ENTRY_ANCHOR" : second ? "TASK_MIDPOINT" : "TASK_OVERHEAD";
        m.trace.add(event,sampleSeq,s,m.demand,m.flangeDemand);
        m.captureStart(s); // only the envelope changes, never the command
        m.waitingAtBoundary=false;
        stopped=WorkBoundary{};
        if (second) {
            require(second->op=="STACK_ACROSS" && m.seq==second->seq &&
                    distance(m.demand,second->delta)<=limitM+1e-12,"stack_segment_envelope");
            // The first half ended with the halfway commanded quaternion.
            // Re-anchor envelopes only. Never seed the arc from tracking error.
            m.begin(*second,s,secondToHome ? &stack9Observation : nullptr);
            second.reset();
            secondToHome=false;
        } else {
            done(m.seq,m.completion);
            m.seq=0;
        }
    }
};

static int session(Device& r, bool allowEnable, bool inward, bool keyboard, bool homeFirst, bool parkOnly,
                   bool stack, bool stackBatch, bool stack9Home, bool stationReturn, bool workEntry, bool restoring,
                   NextSegment* nextSegment = nullptr, bool initialEntry=false,
                   bool task=false, bool resumeTask=false, bool newConnection=true, bool openAfterHome=false) {
    require(!initialEntry || (stationReturn && !workEntry && !restoring),"invalid_station_start");
    require(!openAfterHome || (initialEntry && nextSegment && newConnection),"invalid_station_open_start");
    require(!task || (nextSegment && workEntry && !allowEnable && !initialEntry &&
            !stationReturn && !restoring && !stack && !stackBatch),"invalid_station_task");
    require(!resumeTask || task,"invalid_task_resume");
    TaskPhase phase=task ? TaskPhase::Entry : TaskPhase::None;
    WorkBoundary boundary;
    TaskLegs legs;
    if (nextSegment) *nextSegment = NextSegment::End;
    const bool parkViaHome = homeFirst && parkOnly;
    bool fixedRoute = stationReturn || workEntry || restoring;
#ifdef OFFLINE_FIXTURE
    r.stack9SessionActive = stackBatch || stack9Home || fixedRoute;
#endif
    StationRoute route(nextSegment!=nullptr);
    route.restoring=restoring;
    const Vec& entryHome = (stationReturn || restoring || task) ? *route.home :
                           (stack9Home || workEntry) ? route.workPose() : stationHome;
    bool owned = false, powered = false, opened = false, initialized = false;
    bool verifyingHome = false;
    bool normalMotionStarted = false;
    bool enableIssued = false;
    Stack9Enable release;
    bool inwardUsed = false;
    bool entryLineIssued=false, homeLocked=false, parkLineIssued=false, parkLocked=false;
    int parkTurns=0;
    // Batch size is owned by the camera task. Each additional transfer still
    // requires a fresh STACK_NEXT at the measured, empty overhead return.
    const std::vector<std::string> stackOrder{"POWER","OPEN","STACK_UP","STACK_ACROSS","STACK_DOWN","CLOSE",
        "STACK_UP","STACK_ACROSS","STACK_DOWN","OPEN","STACK_UP","STACK_ACROSS"};
    size_t stackIndex=0;
    unsigned stackNumber=1;
    Vec stackOverhead;
    Motion motion;
    motion.stack9Session = stack9Home || stackBatch || fixedRoute;
    WrenchLog wrenches(motion.stack9Session);
    ThreePick batch;
    modeHistory.reset();
    ControllerStopSnapshot controllerSnapshot;
    HandoffReview handoff;
    int seq = 0, feedbackSeq = 0;
    auto advanceSequence = [&]() {
        // The host chooses when to finish. Never reuse a sequence number
        // even in a long-lived session with many high-rate heartbeats.
        require(seq < std::numeric_limits<int>::max(), "state_sequence_overflow");
        ++seq;
    };
    const char* readPhase = "preflight";
    // Retain the ordinary loop sample, including when the next sample throws.
    flexiv::RobotStates s;
    Clock::time_point feedbackAt{};
    std::string reason;
    bool standaloneStop = false;
    try {
        auto info = r.info();
        require(info.serialNum == "Rizon 4-EXAMPLE" && info.DOF == 7, "unexpected_robot");
        warmup(r,wrenches);
        checkStatus(r,allowEnable ? Stage::Preflight : Stage::Idle);
        const bool disabled = !r.isOperational();
        if (!allowEnable) checkOperationalTransition(!disabled,true);
        seq = 1;
        std::cout << "PK READY HOME_V2" << std::endl;
        std::cout << (resumeTask ? "PK FEATURE STATION_RESUME_V2" :
                      task ? "PK FEATURE STATION_TASK_V2" :
                      initialEntry ? "PK FEATURE STATION_START_V2" :
                      restoring ? "PK FEATURE HOME_RECOVERY_V1" :
                      stationReturn ? "PK FEATURE STATION_HOME_V2" : workEntry ? "PK FEATURE WORK_ENTRY_V2" :
                      parkViaHome ? "PK FEATURE PARK_VIA_HOME_V1" : parkOnly ? "PK FEATURE PARK_ONLY_V1" :
                      stack9Home ? "PK FEATURE STACK9_HOME_V10" : homeFirst ? "PK FEATURE HOME_FIRST_V2" :
                      stackBatch ? "PK FEATURE CAMERA_STACK_BATCH_V9" :
                      stack ? "PK FEATURE CAMERA_STACK_V1" : keyboard ? "PK FEATURE KEYBOARD_V1" :
                      inward ? "PK FEATURE INWARD_V2" : "PK FEATURE CYCLE_V4") << std::endl;
        if (homeFirst || parkOnly || fixedRoute) {
            std::cout << "PK HOME_TCP " << std::setprecision(17);
            writePose(entryHome);
            std::cout << std::endl;
        }
        if (parkOnly) {
            std::cout << "PK PARK_TCP " << std::setprecision(17);
            writePose(stationPark);
            std::cout << std::endl;
            const auto measured=sample(r,Stage::Preflight,wrenches,seq,"park");
            if (parkViaHome) checkLineStart(measured,entryHome);
            else checkParkStart(measured.tcpPose,measured.flangePose,"preflight");
        }
        // The disabled arm can only establish brake-release bounds. Keep
        // these separate from the origin used for mode switching and travel.
        StationRoute inspection(nextSegment!=nullptr);
        const bool settlingEntry=disabled && initialEntry;
        StationRoute& eligibility=settlingEntry ? inspection : route;
        if (fixedRoute) {
            const auto initial=sample(r,Stage::Preflight,wrenches,seq,"route_preflight");
            motion.trace.add("ROUTE_PREFLIGHT",seq,initial);
            // Retaining the jaw state on entry requires a measured route
            // even at a taught work/low pose. Only observation Home is exempt.
            eligibility.select(initial,workEntry && !task,initialEntry,openAfterHome);
            // A persistent connection always begins with station-start or
            // station-home. Later segments keep the same configured tool.
            // A new connection must pass its own stationary preflight.
            if (newConnection && !restoring) {
                require(stationTool(initial.tcpPose,initial.flangePose),
                        eligibility.firstGoal ? "entry_wrong_tool" : "route_wrong_tool");
                motion.trace.add("STATION_TOOL_VERIFIED",seq,initial);
            }
            if (task) require(route.origin==&stack9Observation,"task_not_at_home");
        }
        release.reviewedStart=eligibility.posture;
        release.split=eligibility.split;
        const Vec* enableGoal = eligibility.firstGoal ? eligibility.firstGoal :
                                stationReturn ? eligibility.origin : stack9Home ? &entryHome : nullptr;
        if (disabled) {
            readPhase = "enable";
            flexiv::RobotStates stable;
            awaitEnable(r,seq,enableIssued,release,enableGoal,wrenches,eligibility.origin,
                        settlingEntry ? &stable : nullptr);
            if (settlingEntry) {
                route.select(stable,false,true,openAfterHome);
                // A stable pose may replace the brake pose, but may not
                // silently authorize a different corridor or turn class.
                require((inspection.firstGoal==&inspection.workPose())==(route.firstGoal==&route.workPose()) &&
                        route.split==release.split && route.posture==release.reviewedStart,
                        "entry_outside_overhead_envelope");
                if (!inspection.firstGoal && !openAfterHome)
                    require(inspection.origin==route.origin,"route_start_mismatch");
                motion.trace.add("ROUTE_SETTLED",seq,stable);
            }
        }
        const bool segmentedEntry = initialEntry && route.segmentedEntry();
        auto end = Clock::now()+(enableGoal && enableIssued ? 3s : 60s);
        auto recheck = [&](const flexiv::RobotStates& state) {
            if (restoring) {
                checkRecoveryState(state);
                if (!owned) {
                    require(quiet(state),"not_stationary");
                    require(!atRouteStart(state.tcpPose,stationPark),"recovery_already_home");
                }
                return;
            }
            if (fixedRoute) {
                if (verifyingHome) require(quiet(state),"not_stationary");
                checkBaseRadius(state.tcpPose);
                if (owned && openAfterHome && !route.next && !motion.armReview.empty()) {
                    require(Clock::now()<motion.reviewDeadline,"entry_review_timeout");
                    if (!motion.armReview.matches(state)) {
                        motion.trace.add("ARM_REVIEW_DRIFT",seq,state);
                        throw std::runtime_error("entry_review_drift");
                    }
                }
                if (!owned) {
                    if (route.split) {
                        require(matchRecordedStart(state)==route.posture,"entry_outside_overhead_envelope");
                        if (route.measuredAnchor) checkStartAnchor(state,*route.measuredAnchor);
                    }
                    if (route.firstGoal) route.checkMeasured(state.tcpPose);
                    // The radius was checked above for this same sample.
                    // Compute the origin comparison once for trace and decision.
                    if (!atRouteStart(state.tcpPose,*route.origin)) {
                        motion.trace.add("ROUTE_REJECT",seq,state);
                        throw std::runtime_error("route_start_mismatch");
                    }
                }
            }
            if (!enableGoal || !enableIssued || owned) return;
            release.check(state,*enableGoal);
            require(quiet(state) && release.stable(state.tcpPose),"enable_stability_lost");
        };
        auto checkStackOrientation = [&](bool before, const flexiv::RobotStates& state) {
            // Only station-task/resume pick/place lines after their first
            // actual send. IO, route entry, stationary handovers, the midpoint
            // check, S1 and legacy sessions retain their immediate guards.
            if (task && phase==TaskPhase::Work && motion.seq && motion.sends>0 &&
                    !motion.waitingAtBoundary && stackLine(motion.operation)) {
                motion.observeStackAttitude(seq,state,readPhase,stationHome,before);
                return;
            }
            if (!sameOrientation(state.tcpPose,stationHome,1.)) {
                // The guard checks nominal orientation. Retain the last
                // command separately for diagnosing tracking error.
                motion.trace.add("STACK_ORIENTATION_LIMIT",seq,state,motion.demand,motion.flangeDemand,
                                 readPhase,motion.referenceSeq,motion.seq,stationHome);
                throw std::runtime_error("stack_home_orientation");
            }
        };
        auto readChecked = [&](bool before, const Request* reply=nullptr) {
            readPhase = before ? "before_exchange" : "after_exchange";
            // The same policy applies on both sides of every heartbeat, for
            // translation and rotation. A new action or IO always starts
            // from the normal readiness checks with motion.seq == 0.
            const auto context = nextSegment && owned && motion.seq && !motion.waitingAtBoundary
                ? GuardContext::Stack9Trajectory : GuardContext::Standard;
            // Keep preflight, brake release, switching, JOIN_WORK, the first
            // power command, all trajectories, split-leg checks and JOIN_HOME
            // strict. Only an already-powered and stationary task can pause.
            const bool eligible=task && nextSegment && owned && phase==TaskPhase::Work &&
                powered && !fixedRoute && !motion.seq && !motion.waitingAtBoundary &&
                stackIndex>0 && stackIndex<stackOrder.size() && !handoff.loss;
            if (eligible) {
                handoff.seq=seq;
                handoff.phase=readPhase;
                handoff.lastAction=static_cast<int>(stackIndex)-1;
            }
            // Failed rechecks must not overwrite the prior accepted feedback
            // while its original timestamp and sequence are still in use.
            auto measured=sample(r,owned ? Stage::Active : Stage::Idle,wrenches,seq,readPhase,
                                 false,restoring ? 0. : motion.stack9TranslationReference(),nullptr,context,
                                 eligible ? &handoff : nullptr);
            if (eligible && handoff.loss) {
                const auto deadline=handoff.loss->at+HandoffReview::maximum;
                auto permitRead = [&]() {
                    if (reply) fresh(*reply,end);
                    else requireNoPendingInput();
                    require(Clock::now()<end,"session_timeout");
                    require(Clock::now()<deadline,"handoff_recheck_timeout");
                };
                // No exchange, IO, setpoint, re-enable or mode change here.
                // Do not count any retry as an additional protocol frame.
                const Vec anchor=measured.tcpPose;
                auto verifyHeld = [&]() {
                    permitRead();
                    recheck(measured);
                    motion.checkFeedback(measured,seq,readPhase,false);
                    checkBaseRadius(measured.tcpPose);
                    checkStackOrientation(before,measured);
                    require(quiet(measured),"not_stationary");
                    require(distance(measured.tcpPose,motion.demand)<=Motion::tcpArrivalM &&
                            sameOrientation(measured.tcpPose,motion.demand,Motion::arrivalDeg),
                            "previous_endpoint_no_longer_reached");
                    require(distance(anchor,measured.tcpPose)<=Motion::startStabilityM &&
                            sameOrientation(anchor,measured.tcpPose,Motion::arrivalDeg),"unstable_task_boundary");
                };
                verifyHeld();
                while (handoff.ready<HandoffReview::required) {
                    std::this_thread::sleep_for(HandoffReview::spacing);
                    permitRead();
                    // The final pre-exchange read supplies the synchronous
                    // joint sample and its matching wrench timestamp.
                    readPhase=handoff.ready+1==HandoffReview::required ? handoff.phase : "handoff_recheck";
                    measured=sample(r,Stage::Active,wrenches,seq,readPhase);
                    verifyHeld();
                    ++handoff.ready;
                }
                const auto completed=Clock::now();
                require(completed<deadline,"handoff_recheck_timeout");
                handoff.completed=completed;
            }
            recheck(measured);
            s=std::move(measured);
            feedbackAt = Clock::now();
            feedbackSeq = seq;
            if (owned && before) motion.feedback(seq,s);
            if (owned) motion.checkFeedback(s,seq,readPhase,keyboard || inward || restoring);
            // Only the first UP of the operator-authorized Stack9 entry.
            // Its fixed goal XY is copied from the post-NRT lock, never
            // re-anchored to feedback. Check both RDK reads, including
            // the read immediately before each locally interpolated send.
            if (owned && openAfterHome && segmentedEntry && route.next==1 &&
                route.steps.front().kind=="UP" && motion.seq) {
                const auto& axis=route.steps.front().goal;
                constexpr double startupLiftXYLimitM=.006;
                const double xy=std::hypot(s.tcpPose[0]-axis[0],s.tcpPose[1]-axis[1]);
                if (!(xy<startupLiftXYLimitM-1e-12)) {
                    motion.trace.add("HOME_UP_XY_LIMIT",seq,s,motion.demand,motion.flangeDemand,
                                     readPhase,motion.referenceSeq,motion.seq);
                    throw std::runtime_error("home_up_tcp_xy_limit");
                }
            }
            if (segmentedEntry && motion.waitingAtBoundary) {
                // Both reads must still be within the outgoing leg's envelope.
                require(sameOrientation(s.tcpPose,motion.demand,Motion::arrivalDeg),
                        "route_waypoint_mismatch");
                legs.stopped.observe(s,before,&motion.demand);
            }
            // Entry and return are already checked by the fixed-route policy.
            if (task && owned && !fixedRoute) {
                checkBaseRadius(s.tcpPose);
                checkStackOrientation(before,s);
                if (motion.waitingAtBoundary) legs.stopped.observe(s,before,&motion.demand);
            }
            if (task && owned) {
                if (!motion.seq && ((phase==TaskPhase::Entry && !route.steps.empty() &&
                      route.next==route.steps.size() && route.steps.back().kind=="LOCK") ||
                      (phase==TaskPhase::Work && stackIndex==stackOrder.size())))
                    boundary.observe(s,before);
            }
        };
        auto checkLegacyStack = [&]() {
            if (!nextSegment) require(stationTool(s.tcpPose,s.flangePose),"stack_wrong_tool");
            checkStackOrientation(false,s);
        };
        // One thread owns the RDK. The host still supplies each endpoint;
        // only interpolation within this segment uses the independent clock.
        auto localTranslation = [&]() {
            require(owned && motion.stack9Session && motion.seq && motion.cruise &&
                    !motion.turning && (stackBatch || stack9Home || fixedRoute),"invalid_local_segment");
            MovingHeartbeat pulse;
            auto next = Clock::now();
            auto previous = next;
            while (motion.elapsed < motion.duration || pulse.waiting()) {
                std::this_thread::sleep_until(next);
                const auto now = Clock::now();
                // Anchor to the monotonic 5 ms grid to avoid accumulating
                // normal wakeup jitter. Rebase on a late wakeup instead of
                // making up missed ticks. The step budget still uses real dt.
                if (now-next>250us) next=now;
                next+=5ms;
                pulse.receive(end);
                if (motion.elapsed>=motion.duration && !pulse.waiting()) break;
                if (!pulse.waiting()) advanceSequence();
                readChecked(true);
                pulse.publish(wrenches,seq,s.flangePose);
                pulse.receive(end);
                readChecked(false);
                if (stackBatch && !task) checkLegacyStack();
                if (motion.elapsed < motion.duration) {
                    const int prior = motion.sends;
                    motion.tick(r,s,seq,[&]() { return pulse.permits(end); });
                    if (prior && motion.sends==prior)
                        motion.pausedMs += std::chrono::duration<double,std::milli>(now-previous).count();
                }
                previous=now;
                if (Clock::now()>=next) next=Clock::now()+5ms;
            }
            // No pending acknowledgement may be mistaken for a settling
            // reply, or for permission to start the next action.
            pulse.receive(end);
            motion.challenges=pulse.challenges;
            motion.maxReplyMs=pulse.maxReplyMs;
        };
        for (;;advanceSequence()) {
            const auto cycle = Clock::now();
            require(cycle < end, "session_timeout");
            readChecked(true);
            const auto c = exchange(wrenches,seq, !owned ? "IDLE" : motion.seq ? "MOVING" : "ACTIVE",
                                    s.flangePose,motion.smooth,
                                    motion.stack9Session && !motion.seq ? &s : nullptr);
            fresh(c,end);
            // Re-read after the round trip before accepting any action.
            readChecked(false,&c);
            fresh(c,end);
            // Revalidate the completed waypoint only at the next action boundary.
            // For example, never close after a delay if the TCP has left the grasp pose.
            if (!keyboard && !inward && owned && !motion.seq && !motion.to.empty() && c.op!="PONG")
                require(distance(s.tcpPose,motion.to)<=Motion::tcpArrivalM && motion.tcpAligned(s),
                        "previous_endpoint_no_longer_reached");
            if (task && (c.op=="JOIN_WORK" || c.op=="JOIN_HOME")) {
                const bool toWork=c.op=="JOIN_WORK";
                require(owned && !motion.seq && boundary.ready() && quiet(s) &&
                        Clock::now()>=batch.settleUntil &&
                        (toWork ? (phase==TaskPhase::Entry && !route.steps.empty() &&
                                   route.next==route.steps.size() && route.steps.back().kind=="LOCK" &&
                                   !stackIndex && !initialized && !powered)
                                : (phase==TaskPhase::Work && stackIndex==stackOrder.size() &&
                                   powered && initialized && opened)),
                        "task_boundary_unsafe");
                requireRoutePose(s.tcpPose,stack9Observation);
                requireRoutePose(motion.demand,stack9Observation);
                require(distance(s.tcpPose,motion.demand)<=Motion::tcpArrivalM &&
                        sameOrientation(s.tcpPose,motion.demand,Motion::arrivalDeg),
                        "route_waypoint_mismatch");
                fresh(c,end);
                // Neither a switch nor a stop. No interpolation or IO is issued
                // at the boundary. Preserve all continuous checks and history.
                motion.captureStart(s);
                motion.trace.add(toWork ? "JOIN_WORK" : "JOIN_HOME",seq,s,motion.demand,motion.flangeDemand);
                boundary=WorkBoundary{};
                phase=toWork ? TaskPhase::Work : TaskPhase::Return;
                fixedRoute=stationReturn=!toWork;
                workEntry=false;
                stack=stackBatch=toWork;
#ifdef OFFLINE_FIXTURE
                r.persistentWork=toWork;
#endif
                if (!toWork) {
                    route=StationRoute(nextSegment!=nullptr);
                    route.select(s,false,false);
                    require(route.origin==&stack9Observation,"task_not_at_home");
                }
                done(seq,c.op);
                if (!toWork) route.plan(motion,false);
                std::this_thread::sleep_until(cycle+33ms);
                continue;
            }
            if (inward)
                require(c.op=="PONG" || c.op=="START" || c.op=="INWARD","inward_only");
            if (fixedRoute) {
                const bool verify = stationReturn && !owned && route.origin==route.home &&
                                    c.op=="VERIFY_HOME";
                require(c.op=="PONG" || (!verifyingHome && (verify || (!owned && c.op=="SMOOTH") ||
                        (owned && c.op=="ROUTE_STEP"))),"route_only");
                if (verify) {
                    // Both IDLE reads passed the normal tool, start, and
                    // (when applicable) post-enable checks. From here the
                    // only responses allowed are PONG and terminal STOP.
                    require(quiet(s),"not_stationary");
                    verifyingHome = true;
                    motion.trace.add("VERIFY_HOME",seq,s);
                    done(seq,c.op);
                    std::this_thread::sleep_until(cycle+33ms);
                    continue;
                }
            }
            if (parkOnly) {
                require(stationTool(s.tcpPose,s.flangePose),"park_wrong_tool");
                if (!parkViaHome || homeLocked)
                    require(c.op=="PONG" || (!parkLocked && (c.op=="SMOOTH" ||
                            c.op=="PARK_TURN" || c.op=="PARK_LINE" || c.op=="PARK_LOCK")),"park_only");
            }
            if (keyboard) {
                require(c.op=="PONG" || c.op=="START" || c.op=="JOG" ||
                        c.op=="POWER" || c.op=="OPEN" || c.op=="CLOSE","keyboard_only");
                require(stationTool(s.tcpPose,s.flangePose),"keyboard_wrong_tool");
            }
            if (stack) {
                if (!task) checkLegacyStack();
                if (stackBatch && c.op=="STACK_NEXT") {
                    require(!nextSegment,"station_return_required");
                    require(owned && !motion.seq && quiet(s) && initialized && powered && opened &&
                            stackIndex==stackOrder.size(), "stack_next_before_return");
                    require(stackNumber < std::numeric_limits<unsigned>::max(), "stack_number_overflow");
                    require(!stackOverhead.empty() && distance(s.tcpPose,stackOverhead)<=Motion::tcpArrivalM,
                            "stack_not_at_overhead");
                } else if (c.op != "PONG" && c.op != "START") {
                    require(owned && !motion.seq && stackIndex<stackOrder.size() && c.op==stackOrder[stackIndex],
                            "stack_phase_order");
                    if (stackBatch && stackIndex==2 && stackNumber==1)
                        stackOverhead=c.delta;
                    if (task && (stackIndex==2 || stackIndex+1==stackOrder.size()))
                        require(distance(c.delta,stack9Observation)<=Motion::tcpArrivalM,"task_home_target");
                    if (stackBatch && (stackIndex==2 || stackIndex+1==stackOrder.size()))
                        require(distance(c.delta,stackOverhead)<=Motion::tcpArrivalM, "stack_overhead_changed");
                    ++stackIndex;
                }
            }
            if (homeFirst && !homeLocked)
                require(c.op=="PONG" || c.op=="SMOOTH" || c.op=="ENTRY_LINE" ||
                        c.op=="ENTRY_TURN" || c.op=="ENTRY_LOCK","home_first_required");
            // Stacking and gripper IO require a separate camera-verified session.
            if (stack9Home && homeLocked) require(c.op=="PONG","stack9_home_only");
            if (c.op == "PONG") {
                if (motion.waitingAtBoundary) {
                    require(segmentedEntry || (task && phase==TaskPhase::Work),"task_boundary_unsafe");
                    fresh(c,end);
                    legs.advance(motion,s,c.seq,segmentedEntry);
                } else if (motion.seq) {
                    motion.tick(r,s,c.seq,[&]() { fresh(c,end); return true; },
                                segmentedEntry || (task && phase==TaskPhase::Work && legs.needsCheck(stackIndex)),
                                task && phase==TaskPhase::Work && stackLine(motion.operation) ?
                                    &stationHome : nullptr);
                }
            } else if (fixedRoute && c.op=="ROUTE_STEP") {
                fresh(c,end);
                route.advance(c,s,motion);
            } else if (stackBatch && c.op=="STACK_NEXT") {
                fresh(c,end);
                ++stackNumber;
                stackIndex=2; // Jaw power and the open valve persist across transfers.
                end=Clock::now()+540s;
                done(seq,c.op);
            } else if (parkOnly && c.op.rfind("PARK_",0)==0) {
                require(owned && !motion.seq && quiet(s),"park_unavailable");
                if (c.op=="PARK_LOCK") {
                    require(parkLineIssued && distance(s.tcpPose,stationPark)<=Motion::tcpArrivalM &&
                            sameOrientation(s.tcpPose,stationPark,Motion::arrivalDeg),"park_not_reached");
                    valid(s.q,7);
                    std::cout << std::setprecision(17) << "PK PARK_JOINTS " << s.q[0];
                    for (size_t i=1;i<s.q.size();++i) std::cout << ',' << s.q[i];
                    std::cout << std::endl;
                    parkLocked=true;
                    done(seq,c.op);
                    continue;
                }
                require(!parkLineIssued && distance(s.tcpPose,stationHome)<=Motion::tcpArrivalM,
                        "park_not_at_turn_position");
                Request segment=c;
                if (c.op=="PARK_TURN") {
                    require(++parkTurns<=5,"park_turn_limit");
                    segment.op="HOME_TURN"; // pivot at TCP while it is still at Home
                    segment.delta=turnToward(motion.demand,stationPark);
                } else {
                    require(parkTurns>0 && norm(turnToward(motion.demand,stationPark))<1e-8 &&
                            sameOrientation(s.tcpPose,stationPark,Motion::arrivalDeg),"park_turn_first");
                    parkLineIssued=true;
                    segment.op="INWARD"; // constant orientation, existing smooth line profile
                    for (int i=0;i<3;++i) segment.delta[i]=stationPark[i]-motion.demand[i];
                }
                if (norm(segment.delta)<1e-9) done(seq,c.op);
                else {
                    motion.begin(segment,s);
                    motion.completion=c.op;
                }
            } else if (homeFirst && !homeLocked && c.op.rfind("ENTRY_",0)==0) {
                require(owned && !motion.seq && quiet(s) && stationTool(s.tcpPose,s.flangePose),
                        "entry_unavailable");
                Request segment=c;
                if (c.op=="ENTRY_LINE") {
                    require(!entryLineIssued,"entry_line_repeated");
                    checkLineStart(s,entryHome);
                    checkBaseRadius(s.tcpPose);
                    if (stack9Home && enableIssued) {
                        release.check(s,entryHome);
                        checkBaseRadius(motion.demand);
                        require(distance(motion.demand,entryHome)<=.55 &&
                                sameOrientation(motion.demand,entryHome,15.) &&
                                distance(release.origin,motion.demand)<=.005 &&
                                sameOrientation(release.origin,motion.demand,1.),"entry_reference_changed");
                    }
                    entryLineIssued=true;
                    segment.op="INWARD"; // straight cruise from last demand, fixed orientation
                    for (int i=0;i<3;++i) segment.delta[i]=entryHome[i]-motion.demand[i];
                } else {
                    require(entryLineIssued && distance(s.tcpPose,entryHome)<=.002,"entry_xyz_not_reached");
                    if (c.op=="ENTRY_LOCK") {
                        require(sameOrientation(s.tcpPose,entryHome,.35),"entry_orientation");
                        homeLocked=true;
                        motion.captureStart(s); // the next leg uses the measured Home as its envelope origin
                        motion.turnsLocked=false;
                        motion.turnBudgetUsed=0;
                        if (parkViaHome) {
                            std::cout << std::setprecision(17) << "PK PARK_PIVOT ";
                            writePose(motion.demand);
                            std::cout << std::endl;
                        }
                        done(seq,c.op);
                        continue;
                    }
                    segment.op="HOME_TURN"; // pivot at the configured TCP
                    segment.delta=turnToward(motion.demand,entryHome);
                }
                if (norm(segment.delta)<1e-9) done(seq,c.op);
                else {
                    motion.begin(segment,s);
                    motion.completion=c.op;
                }
            } else if (inward && c.op=="INWARD") {
                require(owned && !inwardUsed && !motion.seq && quiet(s),"inward_unavailable");
                inwardEntry(motion.demand,motion.flangeDemand);
                inwardEntry(s.tcpPose,s.flangePose);
                require(distance(s.tcpPose,motion.demand)<=Motion::startStabilityM &&
                        sameOrientation(s.tcpPose,motion.demand,Motion::arrivalDeg),"inward_start_drift");
                Request line=c;
                const Vec& p=motion.demand;
                const double radius=std::hypot(p[0],p[1]);
                require(radius>.690 && radius<.710,"inward_radius");
                line.delta={-.300*p[0]/radius,-.300*p[1]/radius,0.};
                inwardUsed=true;
                motion.begin(line,s);
            } else if (c.op == "START" || c.op == "CYCLE" || c.op == "CYCLE2" || c.op == "SMOOTH") {
                require(!owned && quiet(s), "bad_start");
                checkBaseRadius(s.tcpPose);
                if (homeFirst) checkLineStart(s,entryHome);
                if (parkOnly && !parkViaHome) checkParkStart(s.tcpPose,s.flangePose,"before_switch");
                if (inward) inwardEntry(s.tcpPose,s.flangePose);
                if (c.op != "START" && !task) batch.number = 1;
                motion.smooth = stack || keyboard || inward || c.op == "SMOOTH";
                motion.doubleTravel = !keyboard && (motion.smooth || c.op == "CYCLE2");
                motion.captureStart(s);
                motion.trace.add("PRE_SWITCH",seq,s);
                fresh(c,end);
                owned = true; // mode transition may throw after taking ownership
                readPhase = "start_mode";
                startMode(r,seq,c,motion,inward,wrenches,route.origin,restoring,openAfterHome && route.firstGoal);
                if (fixedRoute) route.plan(motion,workEntry && !task);
                if (parkOnly && !parkViaHome)
                    checkParkStart(motion.demand,motion.flangeDemand,"locked_feedback");
                if (keyboard) require(stationTool(motion.demand,motion.flangeDemand),"keyboard_wrong_tool");
                if (inward) inwardEntry(motion.demand,motion.flangeDemand);
                end = Clock::now()+(inward ? 55s : 540s);
            } else {
                require(owned && !motion.seq && quiet(s), "not_ready");
                require(Clock::now() >= batch.settleUntil, "cycle_io_settling");
                auto& home = motion.home;
                require(home.phase != Home::Phase::Complete || c.op == "NEXT", "home_complete");
                if (stack && stackLine(c.op)) {
                    const bool returning=task && stackIndex==stackOrder.size();
                    if (returning) {
                        require(c.op=="STACK_ACROSS" && powered && opened &&
                                distance(c.delta,stack9Observation)<=1.e-9,"task_home_target");
                    }
                    const auto leg=task ? legs.first(c,motion,returning) : c;
                    require(initialized && distance(leg.delta,motion.demand)<=.600,"stack_segment_envelope");
                    // Station base Z and the physical table normal are closely
                    // aligned; allow the surveyed inclination during travel.
                    const double dx=c.delta[0]-motion.demand[0], dy=c.delta[1]-motion.demand[1];
                    const double dz=c.delta[2]-motion.demand[2];
                    const double xy=std::hypot(dx,dy), slack=Motion::tcpArrivalM;
                    if (c.op=="STACK_ACROSS") require(std::abs(dz)<=slack+xy*.09,"stack_transit_plane");
                    else {
                        require(xy<=slack+std::abs(dz)*.09,"stack_vertical_only");
                        require((c.op=="STACK_UP" ? dz : -dz)>=-slack,"stack_vertical_direction");
                    }
                    if (!returning && distance(c.delta,motion.demand)<1e-9) {
                        if (task && legs.needsCheck(stackIndex)) {
                            // A repeated overhead still needs the full held
                            // window. Never manufacture a zero-length ramp.
                            motion.operation=motion.completion=c.op;
                            motion.seq=c.seq;
                            motion.waitingAtBoundary=true;
                        } else done(seq,c.op);
                    } else motion.begin(leg,s,returning ? &stack9Observation : nullptr,
                                        returning && legs.second.has_value());
                } else if (keyboard && c.op=="JOG") {
                    motion.begin(c,s);
                } else if (c.op == "NEXT") {
                    batch.next(motion,s.tcpPose,opened);
                    motion.trace.add("NEXT",c.seq,s,motion.demand,motion.flangeDemand);
                    done(seq,c.op);
                } else if (c.op == "HOME_BEGIN") {
                    home.enter(powered && initialized && opened,normalMotionStarted,motion.descentFinished);
                    motion.trace.add("HOME_BEGIN",c.seq,s,motion.demand,motion.flangeDemand);
                    done(seq,c.op);
                } else if (c.op == "HOME_DONE") {
                    home.finish();
                    if (batch.number) batch.finishHome(motion,s.tcpPose);
                    motion.trace.add("HOME_DONE",c.seq,s,motion.demand,motion.flangeDemand);
                    done(seq,c.op);
                } else if (homeMotion(c.op)) {
                    home.authorize(c);
                    if (batch.number && home.returning) {
                        if (c.op == "HOME_LIFT") ThreePick::alongLine(c.delta,motion.descentAxis,-1.);
                        else require(!home.axis.empty(), "cycle_withdraw_first");
                    }
                    motion.begin(c,s);
                } else if (home.active()) {
                    throw std::runtime_error("home_exclusive");
                } else if (c.op == "MOVE" || c.op == "ALIGN" || c.op == "TURN" || c.op == "DESCEND") {
                    require(initialized, "open_first");
                    if (c.op == "ALIGN")
                        require(batch.number && opened && motion.descentAxis.empty(), "align_not_allowed");
                    if (batch.number) batch.checkMotion(c,motion,s.tcpPose,opened);
                    if (c.op == "TURN") require(opened, "turn_only_while_open");
                    if (c.op == "DESCEND") require(opened && !motion.descentFinished, "descent_not_allowed");
                    if (c.op == "MOVE" && !motion.descentAxis.empty())
                        require(motion.descentFinished, "descent_in_progress");
                    motion.begin(c,s);
                    normalMotionStarted = true;
                } else {
                    const bool power = c.op == "POWER";
                    if (power) require(!powered, "already_powered");
                    else {
                        require(powered && (c.op == "OPEN" || c.op == "CLOSE"), "invalid_io");
                        require((keyboard && !initialized) ||
                                (c.op == "OPEN" && !opened) || (c.op == "CLOSE" && opened),
                                "invalid_grip_order");
                    }
                    if (batch.number) batch.checkIO(c,motion,s.tcpPose,initialized);
                    fresh(c,end);
                    r.writeDigitalOutput(power ? 1 : 8, power || c.op == "CLOSE");
                    require(r.isConnected() && Clock::now()-c.sent < 500ms,"io_unconfirmed");
                    if (batch.number || keyboard || stack) batch.settleUntil = Clock::now()+450ms;
                    if (power) powered = true;
                    else {
                        initialized = true;
                        opened = c.op == "OPEN";
                        if (!opened) {
                            motion.turnsLocked = true;
                            motion.descentFinished = true;
                        }
                    }
                    done(seq,c.op);
                }
            }
            if (motion.stack9Session && motion.seq && motion.cruise && motion.elapsed<motion.duration) {
                localTranslation();
                continue; // Re-enter the ordinary, synchronous settling loop.
            }
            const bool ramping = motion.seq && motion.elapsed < motion.duration;
            std::this_thread::sleep_until(cycle+(ramping && motion.smooth ? 10ms :
                                               ramping && motion.fastSegment ? 16ms : 33ms));
        }
    } catch (const ControllerStatusError& loss) {
        controllerSnapshot.capture(r,loss);
        reason = loss.reason;
    } catch (const Stop& stop) {
        standaloneStop = stop.standalone;
    } catch (const std::exception& e) { reason = e.what(); }
      catch (...) { reason = "unknown_failure"; }
    const bool started = owned || enableIssued || verifyingHome;
    StopDiagnostic stopDiagnostic;
    bool confirmed = started && finish(r,controllerSnapshot,stopDiagnostic);
    // Keep the device connection only. Each logical segment must finish in
    // IDLE, with all ownership, sequence, speed and IO state discarded.
    const bool reviewIdle = nextSegment && stackBatch && !started && standaloneStop;
    if (nextSegment && standaloneStop && !cancelled && reason.empty() && !motion.seq &&
        (confirmed || reviewIdle)) {
        NextSegment successor=NextSegment::End;
        if (task) {
            if (phase==TaskPhase::Return && !route.steps.empty() && route.next==route.steps.size() &&
                route.steps.back().kind=="LOCK" && stackIndex==stackOrder.size() && powered && initialized && opened)
                successor=NextSegment::Task;
            else if (phase==TaskPhase::Work && (stackIndex==0 ||
                     (stackIndex==3 && initialized && powered && opened)))
                successor=NextSegment::ResumeTask;
        } else if (fixedRoute && (verifyingHome || (!route.steps.empty() && route.next==route.steps.size())))
            successor=openAfterHome ? NextSegment::OpenAtHome :
                      workEntry ? NextSegment::Work : NextSegment::Entry;
        if (!task && stackBatch) {
            if (stackIndex==stackOrder.size() && initialized && powered && opened)
                successor=NextSegment::Home;
            else if (stackIndex<=3 && (!initialized || opened))
                successor=NextSegment::Work; // stopped before horizontal departure
        }
        if (successor!=NextSegment::End) {
            try {
                readPhase="segment_idle";
                // For a vision hold prior to START we never owned motion.
                // Do not call stop(), change mode, enable or touch the valve.
                // Independently confirm four consecutive idle/stopped samples.
                for (int i=0; i<(reviewIdle ? 4 : 1); ++i) {
                    if (i) std::this_thread::sleep_for(50ms);
                    require(!cancelled,"segment_interrupted");
                    const auto post=sample(r,Stage::Idle,wrenches,seq,readPhase);
                    require(quiet(post),"not_stationary");
                    requireRoutePose(post.tcpPose,
                                      (successor==NextSegment::Entry || successor==NextSegment::OpenAtHome ||
                                       successor==NextSegment::Task ||
                                       successor==NextSegment::ResumeTask)
                                      ? *route.home : route.workPose());
                }
                confirmed=true;
                *nextSegment=successor;
            } catch (const ControllerStatusError& loss) {
                controllerSnapshot.capture(r,loss);
                reason=loss.reason;
            } catch (const std::exception& e) { reason=e.what(); }
              catch (...) { reason="segment_idle_check_failed"; }
        }
    }
    wrenches.drain();
    if (wrenches.trip) wrenches.trip->row.write();
    if ((stack9Home || stationReturn) && enableIssued) {
        release.brake.report();
        for (const auto& row:release.toolSamples) row.write();
    }
    if (!reason.empty()) std::cout << "PK ERROR " << reason << std::endl;
    controllerSnapshot.flush(seq,readPhase,motion.seq,motion.operation,motion.demand,motion.to,
                             stack ? stackNumber : 0,stack && stackIndex ? static_cast<int>(stackIndex)-1 : -1,
                             initialized ? (opened ? "OPEN" : "CLOSE") : nullptr,s,feedbackAt,feedbackSeq,
                             wrenches.trip);
    handoff.flush();
    motion.trace.flush();
    stopDiagnostic.flush(seq);
    std::cout << (confirmed ? "PK STOP_CONFIRMED" : started ?
        "PK STOP_UNCONFIRMED" : "PK NOT_STARTED") << std::endl;
    if (nextSegment && !started && !confirmed) return 2;
    return started && !confirmed ? 3 : reason.empty() ? 0 : 2;
}

// Inter-segment input is deliberately separate from command/reply traffic.
// A complete line is required; never buffer a command for the next segment.
static std::string segmentRequest(Device& r, bool first) {
    std::string line;
    Clock::time_point began{};
    while (true) {
        require(!cancelled,"persistent_cancelled");
        if (!first) {
            require(idle(r) && r.isOperational() && r.isEstopReleased() && !r.isFault()
                    && !r.isRecoveryState(),"persistent_idle_lost");
        }
        require(line.empty() || Clock::now()-began<500ms,"segment_frame_timeout");
        pollfd fd{STDIN_FILENO,POLLIN,0};
        const auto n=poll(&fd,1,50);
        if (!n) continue;
        require(!cancelled && n>0 && fd.revents==POLLIN,"persistent_input_closed");
        char bytes[128];
        const auto count=read(STDIN_FILENO,bytes,sizeof(bytes));
        require(count>0,"persistent_eof");
        if (line.empty()) began=Clock::now();
        line.append(bytes,count);
        require(line.size()<=80,"invalid_segment_frame");
        const auto newline=line.find('\n');
        if (newline==std::string::npos) continue;
        require(newline==line.size()-1,"pipelined_segment");
        line.pop_back();
        return line;
    }
}

// Second segment only, after an explicitly requested and verified Home
// return. No arm ownership, mode switch, automatic output or cleanup write.
// An ACK means the RDK write returned, not that the jaws physically opened.
static int openAtStationHome(Device& r) {
#ifdef OFFLINE_FIXTURE
    r.stationOpening=true;
#endif
    WrenchLog wrenches(true);
    ControllerStopSnapshot snapshot;
    WorkBoundary hold;
    modeHistory.reset();
    flexiv::RobotStates feedback;
    Clock::time_point feedbackAt{}, settleUntil{};
    int seq=1, feedbackSeq=0, acknowledged=0;
    const char* phase="before_exchange";
    bool attempted=false, complete=false;
    std::string reason;
    try {
        std::cout << "PK READY HOME_V2\nPK FEATURE STATION_OPEN_V1\nPK HOME_TCP " << std::setprecision(17);
        writePose(stack9Observation);
        std::cout << std::endl;
        const auto end=Clock::now()+10s;
        auto read=[&](bool before) {
            require(!cancelled && Clock::now()<end,"home_open_expired");
            phase=before ? "before_exchange" : "after_exchange";
            auto state=sample(r,Stage::Idle,wrenches,seq,phase);
            // Acquire using the original one-second stability window. Keep
            // that very same anchor through both valve settling periods.
            if (hold.frames) require(Clock::now()-hold.last<=120ms,"unstable_task_boundary");
            hold.observe(state,before,nullptr,hold.ready() ? 10s : 1s);
            feedback=std::move(state);
            feedbackAt=Clock::now();
            feedbackSeq=seq;
        };
        for (;;++seq) {
            const auto cycle=Clock::now();
            read(true);
            Request c;
            try {
                c=exchange(wrenches,seq,"IDLE",feedback.flangePose,false,&feedback);
            } catch (const Stop& stop) {
                require(stop.standalone && !cancelled && acknowledged==2 && Clock::now()>=settleUntil,
                        "home_open_incomplete");
                read(false);
                require(!cancelled && hold.ready() && Clock::now()<end,"home_open_incomplete");
                complete=true;
                break;
            }
            fresh(c,end);
            read(false);
            fresh(c,end);
            if (c.op!="PONG") {
                require((acknowledged==0 && c.op=="HOME_POWER") ||
                        (acknowledged==1 && c.op=="HOME_OPEN"),"home_open_order");
                require(hold.ready(),"home_open_not_ready");
                require(Clock::now()>=settleUntil,"home_open_settling");
                const bool power=c.op=="HOME_POWER";
                fresh(c,end);
                attempted=true;
                // A failed or ambiguous write must never be replayed.
                try {
                    r.writeDigitalOutput(power ? 1 : 8,power);
                } catch (...) {
                    throw std::runtime_error("home_open_io_unconfirmed");
                }
                require(r.isConnected() && Clock::now()-c.sent<500ms,"home_open_io_unconfirmed");
                read(false);
                fresh(c,end);
                settleUntil=Clock::now()+450ms;
                ++acknowledged;
                done(seq,c.op);
            }
            std::this_thread::sleep_until(cycle+33ms);
        }
    } catch (const ControllerStatusError& loss) {
        snapshot.capture(r,loss);
        reason=loss.reason;
    } catch (const Stop&) { reason="home_open_incomplete"; }
      catch (const std::exception& e) { reason=e.what(); }
      catch (...) { reason="home_open_failed"; }
    wrenches.drain();
    if (wrenches.trip) wrenches.trip->row.write();
    if (!reason.empty()) std::cout << "PK ERROR " << reason << std::endl;
    snapshot.flush(seq,phase,0,"",{}, {},0,-1,acknowledged==2 ? "OPEN" : nullptr,
                   feedback,feedbackAt,feedbackSeq,wrenches.trip);
#ifdef OFFLINE_FIXTURE
    r.reportRouteIO();
    r.stationOpening=false;
#endif
    complete=complete && !cancelled && bool(std::cout);
    std::cout << (complete ? "PK STOP_CONFIRMED" : attempted ?
                  "PK STOP_UNCONFIRMED" : "PK NOT_STARTED") << std::endl;
    return complete ? 0 : 2;
}

static int persistentSession(Device& r, bool allowEnable) {
    std::cout << "PK PERSISTENT STACK9_V18" << std::endl;
    NextSegment expected=NextSegment::Home;
    for (unsigned index=1; ; ++index) {
        require(bool(std::cout),"persistent_output_closed");
        const auto request=segmentRequest(r,index==1);
        if (request=="QUIT") {
            std::cout << "PK BYE" << std::endl;
            return 0;
        }
        require(expected!=NextSegment::End,"segment_incomplete");
        require(index<std::numeric_limits<unsigned>::max(),"segment_counter_overflow");
        if (expected==NextSegment::OpenAtHome) {
            require(index==2 && request=="BEGIN 2 station-open","unexpected_segment");
            expected=NextSegment::End;
            const int rc=openAtStationHome(r);
            std::cout << "PK END " << index << ' ' << rc << std::endl;
            if (rc!=0 || cancelled || !std::cout) return rc ? rc : 2;
            expected=NextSegment::Task;
            continue;
        }
        const bool home=expected==NextSegment::Home, entry=expected==NextSegment::Entry;
        const bool work=expected==NextSegment::Work;
        const bool openAfterHome=index==1 && home && request=="BEGIN 1 station-start-open";
        const bool initialEntry=openAfterHome || (index==1 && home && request=="BEGIN 1 station-start");
        const bool resumeTask=expected==NextSegment::ResumeTask;
        const bool task=resumeTask || expected==NextSegment::Task ||
                        (entry && request=="BEGIN "+std::to_string(index)+" station-task");
        const std::string kind=resumeTask ? "station-resume" : task ? "station-task" :
                               openAfterHome ? "station-start-open" : initialEntry ? "station-start" :
                               home ? "station-home" : entry ? "work-entry" : "camera-stack-batch";
        require(request=="BEGIN "+std::to_string(index)+" "+kind,"unexpected_segment");
#ifdef OFFLINE_FIXTURE
        r.persistentWork=work;
#endif
        const int rc=session(r,index==1 && allowEnable,false,false,false,false,work,work,
                             false,home,entry || task,false,&expected,initialEntry,task,resumeTask,index==1,openAfterHome);
        std::cout << "PK END " << index << ' ' << rc << std::endl;
        if (rc!=0 || cancelled || !std::cout) return rc ? rc : 2;
    }
}
int main(int argc, char** argv) {
    std::signal(SIGPIPE,SIG_IGN);
    for (int sig : {SIGINT,SIGTERM,SIGHUP}) std::signal(sig,cancel);
    try {
        const bool inward=argc>=3 && std::string(argv[2])=="--inward";
        const bool keyboard=argc>=3 && std::string(argv[2])=="--keyboard";
        const bool stackBatch=argc>=3 && std::string(argv[2])=="--camera-stack-batch";
        const bool stack=stackBatch || (argc>=3 && std::string(argv[2])=="--camera-stack");
        const bool parkViaHome=argc>=3 && std::string(argv[2])=="--park-via-home";
        const bool stack9Home=argc>=3 && std::string(argv[2])=="--stack9-home";
        const bool initialEntry=argc>=3 && std::string(argv[2])=="--station-start";
        const bool stationReturn=initialEntry || (argc>=3 && std::string(argv[2])=="--station-home");
        const bool workEntry=argc>=3 && std::string(argv[2])=="--work-entry";
        const bool restoring=argc>=3 && std::string(argv[2])=="--recover-home";
        const bool persistent=argc>=3 && std::string(argv[2])=="--stack9-persistent";
        const bool homeFirst=parkViaHome || stack9Home || (argc>=3 && std::string(argv[2])=="--home-first");
        const bool parkOnly=parkViaHome || (argc>=3 && std::string(argv[2])=="--park-only");
        const int options=(inward || keyboard || stack || homeFirst || parkOnly || stationReturn || workEntry || restoring || persistent) ? 3 : 2;
        require(argc == options || (!workEntry && !restoring && argc == options+1 && std::string(argv[options]) == "--enable"),
                "invalid_arguments");
#ifdef OFFLINE_FIXTURE
        Device robot(argv[1]);
#else
        std::string ip(argv[1]);
        require(ip.rfind("198.51.100.",0)==0 && ip!="198.51.100.100", "wrong_local_ip");
        Device robot("198.51.100.100",ip);
#endif
        if (persistent) return persistentSession(robot,argc==options+1);
        return session(robot,argc == options+1,inward,keyboard,homeFirst,parkOnly,stack,stackBatch,
                       stack9Home,stationReturn,workEntry,restoring,nullptr,initialEntry);
    } catch (const std::exception& e) {
        std::cout << "PK ERROR " << e.what() << "\nPK NOT_STARTED" << std::endl;
        return 2;
    }
}
