#pragma once
#include <flexiv/Data.hpp>
#include <array>
#include <limits>

// Only compiled into pick_fixture. No RDK client or network code.
struct Device {
    std::string scenario;
    flexiv::Mode mode = flexiv::IDLE;
    std::vector<double> tcp{.42, -.13, .46, 0, 1, 0, 0};
    int commands = 0;
    std::vector<std::array<double,3>> sentPoints;
    int samples = 0;
    int activeSamples = 0;
    int ioWrites = 0;
    int taskWrites = 0;
    mutable int handoffReads = 0;
    bool persistentWork = false;
    bool stationOpening = false;
    bool stack9SessionActive = false;
    bool rising = true;
    bool sampledSlow = false, sampledFast = false, sampledAcross = false;
    std::array<std::array<double,3>,20> velocityHistory{};
    std::array<double,3> delayedVelocity{};
    double latestSpeed = 0., peakFeedback = 0., peakBrakingLag = 0.;
    bool transientModeLoss = false;
    bool modeLossObserved = false;
    mutable bool taskGuardTriggered = false;
    mutable int entryFaultChecks = 0, returnFaultChecks = 0, movingReadyChecks = 0;
    mutable int turnFaultChecks = 0, placeFaultChecks = 0;
    int movingModeChecks = 0;
    double lossHeight = std::numeric_limits<double>::infinity();
    bool enabled = false;
    int releaseSamples = 0;
    int wrenchReads = 0;
    int readsSinceSend = 0;
    int toolReads = 0;
    int toolInjections = 0;
    std::array<unsigned,3> tiltReads{};
    bool wrenchTriggered = false;
    Clock::time_point operationalAt{};
    explicit Device(const std::string& scene) : scenario(scene) {
        if (scenario=="inward" || scenario=="enable-inward" || scenario=="inward-bad-tool" ||
            scenario=="inward-tcp-over" || scenario=="park" || scenario=="enable-park" || injectStackLoss() ||
            speedScenario() || stack9Release() || stackWrench())
            tcp={.6985918879508972,-.04050702229142189,.10345160961151123,
                 .0007662099877919922,.4113519899581298,.911473835443835,.002097756193219379};
        // Full XYZ distance to Home goes from 549.0 to 551.0 mm on release.
        if (scenario=="enable-stack9-route") tcp[0]=.151;
        if (fixedRoute()) {
            tcp={.6985918879508972,-.04050702229142189,.10345160961151123,
                 .0007662099877919922,.4113519899581298,.911473835443835,.002097756193219379};
            if (scenario=="route-high" || scenario=="route-high-residual" || scenario=="route-high-offset") {
                tcp[0]=.6984051861958523;
                tcp[1]=-.04069468507627347;
                tcp[2]=scenario=="route-high" ? .14548415909660953 : .160;
            }
            if (scenario=="route-observe" || scenario=="enable-route-observe" ||
                    scenario=="route-previous-v12" || scenario=="route-above-v13" ||
                    scenario.rfind("route-task-",0)==0) {
                tcp[0]=.31549361153546696;
                tcp[1]=-.2919904885344351;
                tcp[2]=scenario=="route-previous-v12" ? .14266136790970832 : .160;
                if (scenario=="route-above-v13") {
                    tcp[0]+=.020;
                    tcp[2]=.190;
                }
            }
            if (scenario.rfind("route-measured",0)==0 || scenario.rfind("enable-route-measured",0)==0) {
                // pick_20261216_151729_066166 ROUTE_PREFLIGHT, converted from xyzw to RDK wxyz.
                // Only the TCP at startup is measured. All later motion is synthetic.
                tcp={.6933348178863525,-.04040280357003212,.14037100970745087,
                     -.006511913184190864,.41125595805601023,.9114942006916875,-.002110463346357912};
                // pick_20261216_153854_629559 ROUTE_PREFLIGHT, RDK wxyz.
                if (releaseTool())
                    tcp={.693342387676239,-.040443304926157,.1403869241476059,
                         -.006488577802328278,.41127204095964004,.9114870847993715,-.0021215388139163172};
                // pick_20261216_214334_166392 ROUTE_PREFLIGHT. Only the over-limit
                // case shifts Y, keeping the first leg and base radius in bounds.
                if (scenario=="route-measured-214334" || scenario=="enable-route-measured-214334" ||
                    scenario=="route-measured-214334-over") {
                    tcp={.6548309922218323,.1753915548324585,.1458730399608612,
                         .0017124986416488578,.4118013471722039,.9112658103261717,-.003367602432910157};
                    if (scenario=="route-measured-214334-over") tcp[1]+=.030;
                }
                if (scenario=="route-measured-radius") tcp[0]=1.001;
                // 20261224_222945_056423 sample 20. Only the first stationary
                // state is measured, not the motion or post-lift telemetry.
                if (reviewedEntry()) {
                    tcp={.2919491231441498,-.3186796009540558,.10962994396686554,
                         .016126537695527077,.23939667642116547,.9707241058349609,-.011127840727567673};
                    if (scenario=="route-measured-222945-position") {
                        // A +2.1 mm offset alone is now a measured entry. Keep
                        // this negative control beyond the two 15 deg groups.
                        tcp[0]+=.0021;
                        yawFromHome(30.01);
                    }
                    if (usesSettledRecording()) tcp=settledRecording();
                    // pick_20261224_232321_434547. PRE_SWITCH and SWITCH_SAMPLE
                    // are measured TCP/flange pairs. The failed sample had no q.
                    if (scenario=="route-measured-232321")
                        tcp={.29057401418685913,-.3166455030441284,.1088627502322197,
                             .015284369277642502,.24711603734061952,.9688381285191764,-.007261740308917794};
                    if (scenario=="enable-route-measured-230151-shift") {
                        // Synthetic pre-release posture. Keep the 22:29:45 XYZ and q.
                        // Quaternion = SLERP 0.10 deg toward 23:01:51, so release
                        // stays inside the separate 1 deg movement guard.
                        tcp[3]=.016043698173178203;
                        tcp[4]=.24015639700115415;
                        tcp[5]=.9705421104615349;
                        tcp[6]=-.010747862542002655;
                    }
                }
                if (entry132118() || scenario=="route-measured-132118-near30" ||
                        scenario=="route-measured-132118-over30") {
                    // pick_20261227_132118_448327, sole ROUTE_PREFLIGHT packet.
                    // Preserve XYZ. Only the angle-boundary controls change
                    // orientation, and their flanges are reconstructed below.
                    tcp={.28980547189712524,-.3121536076068878,.1065673828125,
                         .012165335057437795,.24421025913852223,.9696273247856013,-.00601705771571043};
                    if (!entry132118())
                        yawFromHome(scenario=="route-measured-132118-near30" ? 29.90 : 30.01);
                }
                // Both 2026-12-17 S1 interruptions are measured ROUTE_PREFLIGHT
                // poses. Convert the archived xyzw to RDK wxyz. All commands,
                // joint telemetry and feedback following the first send are synthetic.
                if (scenario=="route-measured-190242")
                    tcp={.6997442245483398,.24721409380435944,.07724644243717194,
                         -.0010364053069359766,.41186743037303725,.9112430603535692,.000480228500221256};
                if (scenario.rfind("route-measured-190300",0)==0)
                    tcp={.699744701385498,.2472112774848938,.07724685221910477,
                         -.0010359120591712275,.41186531597572523,.9112440174959922,.0004784978428036628};
                // Comparison only. Simulate a higher empty tool with the
                // same measured XY and orientation, not a live clearance check.
                if (scenario=="route-measured-190300-raised") tcp[2]+=.060;
            }
            if (scenario=="route-park" || scenario=="enable-route-park" || scenario=="route-park-angle" ||
                scenario=="route-park-turn-monitor" ||
                scenario=="enable-route-park-tool-return" || scenario=="enable-route-park-mode-s1") {
                tcp={.3155626654624939,-.29192107915878296,.12711511552333832,
                     -.009361864067614079,.47663992643356323,.8789818286895752,-.010846938006579876};
            }
            if (scenario=="route-over" || scenario=="enable-route-over") tcp[0]+=.0021;
            if (scenario=="route-switch-over") tcp[0]+=.0017;
            if (scenario=="route-park-angle" || scenario=="route-low-angle" || scenario=="route-low-offset" ||
                    scenario=="route-high-residual" || scenario=="route-high-offset" ||
                    scenario=="route-task-tilt" || scenario=="route-task-tilt-end") {
                const double deg = scenario=="route-low-angle" ? .36 : scenario=="route-park-angle" ? .26 :
                                   scenario=="route-high-residual" ? .30 : .18;
                const double h=deg*std::acos(-1.)/360., c=std::cos(h), k=std::sin(h);
                const auto p=tcp;
                tcp[3]=c*p[3]-k*p[6]; tcp[4]=c*p[4]-k*p[5];
                tcp[5]=c*p[5]+k*p[4]; tcp[6]=c*p[6]+k*p[3];
            }
            if (recovery()) {
                // RDK wxyz. Only the initial TCPs were observed, not a recovery trajectory.
                // 2026-12-15 pick_223038_655849 and pick_223058_562964 ROUTE_PREFLIGHT.
                tcp=scenario=="route-recover-223038" ?
                    Vec{.31684449315071106,-.2923144996166229,.12595227360725403,
                        -.010719076714322456,.47727572846748295,.8785988675363846,-.012530378047313145} :
                    Vec{.3168432414531708,-.29231271147727966,.12595076858997345,
                        -.010720840761836863,.47727713463286814,.8785981027201425,-.012528935571878085};
                const Vec park{.3155626654624939,-.29192107915878296,.12711511552333832,
                               -.009361864183701189,.47663993234389807,.8789818395889495,-.010846938141081902};
                if (scenario=="route-recover-angle-only") std::copy_n(park.begin(),3,tcp.begin());
                if (scenario=="route-recover-already") tcp=park;
                if (scenario=="route-recover-xyz-only" || scenario=="route-recover-outside") {
                    tcp=park;
                    tcp[0]+=scenario=="route-recover-xyz-only" ? .0024 : .00301;
                }
                if (scenario=="route-recover-angle-over") {
                    const double half=.51*std::acos(-1.)/360., a=std::cos(half), b=std::sin(half);
                    tcp=park;
                    tcp[3]=a*park[3]-b*park[6]; tcp[4]=a*park[4]-b*park[5];
                    tcp[5]=a*park[5]+b*park[4]; tcp[6]=a*park[6]+b*park[3];
                }
            }
        }
        if (scenario=="park-via-home" || scenario=="enable-park-via-home") {
            // Read-only TCP sample at 18:45 on 2026-12-09, RDK wxyz order.
            tcp={.6945720315,-.04010838643,.09783688933,
                 -.004916104022,.4119809568,.9111775756,-.001727216295};
            // Normalize the rounded recording before applying the flange offset.
            // Otherwise the fixture changes its own TCP when the first command
            // replaces the recorded quaternion with a unit quaternion.
            const double qnorm=std::hypot(std::hypot(tcp[3],tcp[4]),std::hypot(tcp[5],tcp[6]));
            for (int i=3;i<7;++i) tcp[i]/=qnorm;
        }
        if (scenario == "long-tool") {
            // Flange-to-tool offset [30, 0, 300] mm with a 90° TCP yaw.
            tcp = {.45, -.13, .26, 0, std::sqrt(.5), -std::sqrt(.5), 0};
        }
        if (scenario.rfind("home-first",0)==0) {
            const double a=.04, c=std::cos(a), k=std::sin(a);
            const double w=.0007662099877919922,x=.4113519899581298,
                         y=.911473835443835,z=.002097756193219379;
            tcp={.681,-.051,.111,c*w-k*z,c*x-k*y,c*y+k*x,c*z+k*w};
        }
        if (scenario=="home-first-low") {
            // Replay the measured 16:22 switch height with a short translation to Home.
            tcp[0]=.696;
            tcp[1]=-.042;
            tcp[2]=.10143434177405883;
        }
        if (scenario=="home-first-delayed") {
            // 2026-12-14 17:00:18, measured post-switch TCP in RDK wxyz.
            // Only the starting pose is recorded. Feedback delay is synthetic.
            tcp={.69952821731567383,-.040207091718912125,.10266513377428055,
                 -.00093102176113134684,.41174110934187047,.91130036478539911,.00019292072178785763};
        }
        if (scenario=="home-first-radius-limit" || scenario=="home-first-radius-over" ||
            scenario=="keyboard-radius-limit" || scenario=="keyboard-radius-over") {
            // 960 and 280 mm form an exactly 1000 mm radius.
            tcp[0]=scenario.find("-over")==std::string::npos ? .960 : .961;
            tcp[1]=0.;
            tcp[2]=.280;
        }
    }
    bool stack9Release() const { return scenario.rfind("enable-stack9-",0)==0; }
    bool releaseTool() const { return scenario.rfind("enable-route-measured-tool-",0)==0; }
    bool entry132118() const {
        return scenario=="route-measured-132118" || scenario=="enable-route-measured-132118";
    }
    bool entry134300() const {
        return scenario=="enable-route-measured-134300" || scenario=="route-measured-134300" ||
               scenario=="route-measured-134300-repeat" || scenario=="route-measured-134300-after" ||
               scenario=="route-measured-134300-force" ||
               scenario=="route-measured-134300-xy-below" ||
               scenario=="route-measured-134300-xy-limit";
    }
    void replay134300(flexiv::RobotStates& s) {
        // pick_20261227_134300_775923/home/startup_poses.jsonl. Only poses and
        // joints were archived here. The enable transition, timing, velocity,
        // wrench and feedback after seq 333 are synthetic, never commands.
        struct Sample { Vec tcp, flange, joints; };
        static const Sample rows[] = {
            // ROUTE_PREFLIGHT and PRE_SWITCH. Each pose uses RDK wxyz order.
            {{0.2897828221321106,-0.3122144639492035,0.10658512264490128,0.012168950055935757,0.2442409177853219,0.9696193658344031,-0.006047820500777573},
             {0.2856539785861969,-0.3086799681186676,0.306511253118515,0.012168950055935757,0.2442409177853219,0.9696193658344031,-0.006047820500777573},
             {-0.312048077583313,-0.10660505294799805,-0.244299054145813,2.48376727104187,0.03768664225935936,1.0253404378890991,-0.09671224653720856}},
            {{0.29151424765586853,-0.31287792325019836,0.10764975100755692,0.013551475621567811,0.24192759647024487,0.9701722961544648,-0.007287753356278039},
             {0.28696027398109436,-0.30873772501945496,0.3075542747974396,0.013550049929492805,0.24192932791170216,0.9701718905784015,-0.007286918047471006},
             {-0.31041958928108215,-0.1055910587310791,-0.24458567798137665,2.4827961921691895,0.03440873324871063,1.0268170833587646,-0.09730785340070724}},
            // Measured SWITCH_SAMPLE sequence 324..333.
            {{0.2919211983680725,-0.3130016326904297,0.10728330165147781,0.013319707617130897,0.24227728207050503,0.9700903995593839,-0.00699433086421198},
             {0.2874304950237274,-0.3089967668056488,0.30719277262687683,0.013319707617130897,0.24227728207050503,0.9700903995593839,-0.00699433086421198},
             {-0.3479224145412445,-0.1115926206111908,-0.2062339037656784,2.476160764694214,0.03015942871570587,1.0262728929519653,-0.09221257269382477}},
            {{0.2919211983680725,-0.3130016326904297,0.10728330165147781,0.013319707617130897,0.24227728207050503,0.9700903995593839,-0.00699433086421198},
             {0.2874304950237274,-0.3089967668056488,0.30719277262687683,0.013319707617130897,0.24227728207050503,0.9700903995593839,-0.00699433086421198},
             {-0.3479224145412445,-0.1115926206111908,-0.2062339037656784,2.476160764694214,0.03015942871570587,1.0262728929519653,-0.09221257269382477}},
            {{0.29192763566970825,-0.3129936754703522,0.10728530585765839,0.013313120470868389,0.242270742250939,0.9700920756579825,-0.0070009298021181336},
             {0.28744009137153625,-0.30898693203926086,0.3071947991847992,0.013313120470868389,0.242270742250939,0.9700920756579825,-0.0070009298021181336},
             {-0.34864723682403564,-0.11165957897901535,-0.20547516644001007,2.4760727882385254,0.029989197850227356,1.026253581047058,-0.0920414924621582}},
            {{0.2919267416000366,-0.3129936158657074,0.1072852686047554,0.013311537028377906,0.24227278017766934,0.9700915846766687,-0.007001450309364049},
             {0.28743988275527954,-0.3089867830276489,0.3071947693824768,0.013311537028377906,0.24227278017766934,0.9700915846766687,-0.007001450309364049},
             {-0.3486894369125366,-0.11166385561227798,-0.2054315209388733,2.4760684967041016,0.02998083271086216,1.0262502431869507,-0.09203259646892548}},
            {{0.29193243384361267,-0.31298986077308655,0.10728754103183746,0.013309786265532947,0.24227893660718694,0.9700900439646406,-0.007005217108583969},
             {0.28744664788246155,-0.30898168683052063,0.30719703435897827,0.013309786265532947,0.24227893660718694,0.9700900439646406,-0.007005217108583969},
             {-0.3493157625198364,-0.11172084510326385,-0.20478026568889618,2.475985050201416,0.029849948361516,1.0262399911880493,-0.09188529849052429}},
            {{0.29193127155303955,-0.31299078464508057,0.10728751122951508,0.013308643896342655,0.24228274096958338,0.9700891085144158,-0.007005352782858226},
             {0.28744596242904663,-0.3089826703071594,0.30719703435897827,0.013308643896342655,0.24228274096958338,0.9700891085144158,-0.007005352782858226},
             {-0.34937143325805664,-0.11172720789909363,-0.2047223597764969,2.4759771823883057,0.029837528243660927,1.0262398719787598,-0.09187246114015579}},
            {{0.29193100333213806,-0.31298917531967163,0.10728851705789566,0.013304045536048976,0.2422836741373529,0.970088907315667,-0.007009673457095727},
             {0.28744789958000183,-0.3089798092842102,0.30719807744026184,0.013304045536048976,0.2422836741373529,0.970088907315667,-0.007009673457095727},
             {-0.3499225378036499,-0.11177920550107956,-0.20416359603405,2.47591495513916,0.0297223012894392,1.0262287855148315,-0.09175436943769455}},
            {{0.2919297516345978,-0.3129899799823761,0.10728788375854492,0.013303815422739325,0.24228681688678635,0.9700881268674392,-0.007009491343155233},
             {0.2874467372894287,-0.30898070335388184,0.3071974217891693,0.013303815422739325,0.24228681688678635,0.9700881268674392,-0.007009491343155233},
             {-0.3499397337436676,-0.11177981644868851,-0.2041478455066681,2.4759140014648438,0.029717523604631424,1.0262280702590942,-0.09174972772598267}},
            {{0.2919294238090515,-0.3129916489124298,0.10729022324085236,0.013302763302780738,0.24228622584084253,0.970088266098221,-0.007012648205763219},
             {0.28744712471961975,-0.3089812695980072,0.30719977617263794,0.013302763302780738,0.24228622584084253,0.970088266098221,-0.007012648205763219},
             {-0.35042804479599,-0.11182229965925217,-0.20365197956562042,2.4758503437042236,0.02962285839021206,1.0262199640274048,-0.09166842699050903}},
            {{0.29192954301834106,-0.31299179792404175,0.10729070752859116,0.013304219469604658,0.24228915368959214,0.9700875200926631,-0.007011926208487248},
             {0.28744661808013916,-0.3089815378189087,0.30720025300979614,0.013304219469604658,0.24228915368959214,0.9700875200926631,-0.007011926208487248},
             {-0.3504607379436493,-0.11182645708322525,-0.2036198377609253,2.4758479595184326,0.02961667627096176,1.0262198448181152,-0.0916634202003479}},
            {{0.29192915558815,-0.3129900097846985,0.10729113221168518,0.01330317388439708,0.24228988912887311,0.9700873624285127,-0.00701031005101089},
             {0.2874464690685272,-0.30898046493530273,0.30720067024230957,0.01330317388439708,0.24228988912887311,0.9700873624285127,-0.00701031005101089},
             {-0.3509109318256378,-0.11186204850673676,-0.20316149294376373,2.4757885932922363,0.029546156525611877,1.0262091159820557,-0.09159489721059799}},
            {{0.29193150997161865,-0.3129899799823761,0.1072932779788971,0.01330563819243633,0.24228664119417714,0.9700881393648715,-0.007010374792932734},
             {0.28744783997535706,-0.30898019671440125,0.3072028160095215,0.01330563819243633,0.24228664119417714,0.9700881393648715,-0.007010374792932734},
             {-0.3509231209754944,-0.11186482012271881,-0.2031516283750534,2.4757888317108154,0.02954239211976528,1.0262088775634766,-0.09159088879823685}},
            {{0.2919325530529022,-0.3129890561103821,0.10729435086250305,0.013304491743131421,0.2422785798261378,0.9700901665646388,-0.0070106341709120475},
             {0.28744933009147644,-0.308979332447052,0.30720388889312744,0.013304491743131421,0.2422785798261378,0.9700901665646388,-0.0070106341709120475},
             {-0.35131072998046875,-0.11189808696508408,-0.2027498185634613,2.4757351875305176,0.029477566480636597,1.0261986255645752,-0.09154241532087326}},
            {{0.2919314503669739,-0.31298887729644775,0.10729401558637619,0.013303892931439566,0.2422841235814695,0.9700887977529543,-0.0070095911047506594},
             {0.2874484062194824,-0.3089795708656311,0.3072035610675812,0.013303892931439566,0.2422841235814695,0.9700887977529543,-0.0070095911047506594},
             {-0.35136088728904724,-0.11190059036016464,-0.20270203053951263,2.475728988647461,0.029467269778251648,1.0261985063552856,-0.09153181314468384}},
            {{0.29193052649497986,-0.3129882514476776,0.10729522258043289,0.013301356998969236,0.24228565947482578,0.9700884444241709,-0.0070102146562926355},
             {0.287448525428772,-0.30897894501686096,0.3072047829627991,0.013301356998969236,0.24228565947482578,0.9700884444241709,-0.0070102146562926355},
             {-0.3516997992992401,-0.11193457245826721,-0.20236241817474365,2.4756877422332764,0.029402950778603554,1.0261895656585693,-0.09146536886692047}},
            {{0.29192984104156494,-0.3129896819591522,0.10729540884494781,0.01330163792178396,0.24228860377349093,0.9700877046195254,-0.007010296435279576},
             {0.2874477505683899,-0.3089803159236908,0.3072049915790558,0.01330163792178396,0.24228860377349093,0.9700877046195254,-0.007010296435279576},
             {-0.35172203183174133,-0.11193482577800751,-0.20234271883964539,2.4756836891174316,0.02940039336681366,1.02618408203125,-0.09146013110876083}},
            {{0.2919251322746277,-0.31299591064453125,0.10729735344648361,0.013300449744096386,0.2422930328780119,0.9700865859829648,-0.00701426769488325},
             {0.2874439060688019,-0.3089850842952728,0.3072068989276886,0.013300449744096386,0.2422930328780119,0.9700865859829648,-0.00701426769488325},
             {-0.3520485758781433,-0.1119639053940773,-0.20202532410621643,2.4756462574005127,0.029333552345633507,1.0261825323104858,-0.0914081484079361}},
            {{0.29192447662353516,-0.3129965662956238,0.10729732364416122,0.013300499830634341,0.24229428084325186,0.9700862730164725,-0.007014348146237481},
             {0.28744322061538696,-0.30898571014404297,0.3072068989276886,0.013300499830634341,0.24229428084325186,0.9700862730164725,-0.007014348146237481},
             {-0.35206857323646545,-0.11196418851613998,-0.20200982689857483,2.4756407737731934,0.029328294098377228,1.026179552078247,-0.09140440076589584}},
            {{0.29192331433296204,-0.31300097703933716,0.1073010116815567,0.013304822781592073,0.2422934418543012,0.9700864337176582,-0.007012905396634762},
             {0.2874402403831482,-0.3089902698993683,0.3072105348110199,0.013304822781592073,0.2422934418543012,0.9700864337176582,-0.007012905396634762},
             {-0.35239773988723755,-0.11198820173740387,-0.20168893039226532,2.4755961894989014,0.02928156778216362,1.02617347240448,-0.09137537330389023}},
        };
        static_assert(sizeof(rows)/sizeof(*rows)==21);
        int index=enabled || scenario!="enable-route-measured-134300" ? 1 : 0;
        if (mode!=flexiv::IDLE) {
            // The recording ends on the first read of pair 10. Hold the last
            // sample. Negative controls repeat the drift or delay it one read.
            int i=scenario=="route-measured-134300-repeat" ? activeSamples%20 : activeSamples;
            if (scenario=="route-measured-134300-after" && i==18) --i;
            index=2+std::min(i,18);
        }
        const auto& row=rows[index];
        tcp=s.tcpPose=row.tcp;
        s.flangePose=row.flange;
        s.q=row.joints;
    }
    void yawFromHome(double degrees) {
        // Synthetic protocol boundaries only. Z rotation times the surveyed
        // Home attitude in RDK wxyz. No corresponding physical q is asserted.
        const double h=degrees*std::acos(-1.)/360., c=std::cos(h), k=std::sin(h);
        const double w=.0007662099877919922, x=.4113519899581298,
                     y=.911473835443835, z=.002097756193219379;
        tcp[3]=c*w-k*z; tcp[4]=c*x-k*y; tcp[5]=c*y+k*x; tcp[6]=c*z+k*w;
    }
    // 20261224_230151_081300 sample 20, controller TCP, RDK wxyz.
    // The sequence between recordings is synthetic, never live feedback.
    static Vec settledRecording() {
        return {.2905704081058502,-.31664595007896423,.10886217653751373,
                .015282884240150452,.2471199482679367,.9688371419906616,-.007260320708155632};
    }
    bool switchRecordingOnEnable() const {
        return scenario=="enable-route-measured-230151-shift" ||
               scenario=="enable-route-measured-230151-over";
    }
    bool usesSettledRecording() const {
        return (scenario=="route-measured-232321" || scenario.rfind("route-measured-230151",0)==0 ||
                scenario.rfind("enable-route-measured-230151",0)==0) &&
               (enabled || !switchRecordingOnEnable());
    }
    bool reviewedEntry() const {
        return scenario.rfind("route-measured-222945",0)==0 ||
               scenario.rfind("enable-route-measured-222945",0)==0 ||
               switchRecordingOnEnable() || usesSettledRecording();
    }
    bool fixedRoute() const { return scenario.rfind("route-",0)==0 || scenario.rfind("enable-route-",0)==0; }
    bool recovery() const { return scenario.rfind("route-recover-",0)==0; }
    bool releaseSpike() const {
        return scenario=="enable-stack9-spike" || scenario=="enable-stack9-first-ready" ||
               scenario=="enable-stack9-ready-loss";
    }
    bool replayInward() const {
        return scenario=="enable-inward" || scenario=="inward-persistent";
    }
    bool injectStackLoss() const { return scenario.rfind("stack-operational-loss",0)==0; }
    bool stackWrench() const { return scenario.rfind("stack-wrench-",0)==0; }
    bool speedScenario() const { return scenario.rfind("stack-speed-",0)==0; }
    bool liftLostOperational() const { return mode!=flexiv::IDLE && tcp[2]>=lossHeight; }
    // Strictly inside the direct first and last traverses. Drive these
    // from feedback, not a getter. The valve opens before departure.
    bool taskEntryWindow() const {
        return mode!=flexiv::IDLE && ioWrites==2 && tcp[1]<-.26 && tcp[0]>.331 && tcp[0]<.336;
    }
    bool taskReturnWindow() const {
        return mode!=flexiv::IDLE && ioWrites==4 && tcp[1]>.16 && tcp[1]<.18 && tcp[2]>.14;
    }
    // The first 2.95-degree turn from the original park moves qx from
    // .47664 to about .454. Exclude both endpoints and stationary checks.
    bool parkTurnWindow() const {
        return mode!=flexiv::IDLE && scenario=="route-park-turn-monitor" && tcp[4]>.462 && tcp[4]<.471;
    }
    // A synthetic getter-only UNKNOWN near the measured S1 green descent
    // from pick_20261217_183417_828980. Keep the simulated command mode NRT.
    bool s1PlaceWindow() const {
        return scenario=="enable-route-park-mode-s1" && mode!=flexiv::IDLE && ioWrites==3 &&
               tcp[0]>.69 && tcp[1]>.24 && tcp[2]>=.076 && tcp[2]<=.081;
    }
    bool isConnected() const {
        if (scenario=="route-task-disconnect" && taskEntryWindow()) return false;
        if (scenario=="stop-poll-disconnect" && activeSamples && mode==flexiv::IDLE) return false;
        return scenario != "offline" && !(scenario == "disconnect" && commands > 1);
    }
    bool isBusy() const {
        if (liftLostOperational() && scenario=="stack-operational-loss-partial")
            throw std::runtime_error("fixture_busy_unavailable");
        return scenario == "busy";
    }
    bool isStopped() const {
        // Brake release may report operational before stopped is stable.
        if (scenario == "enable-transition" && enabled && Clock::now() < operationalAt+250ms)
            return false;
        return mode == flexiv::IDLE && scenario != "not-stopped";
    }
    bool isFault() const {
        if (scenario=="route-task-recheck-fault" && handoffReads==2) return true;
        if (parkTurnWindow()) ++turnFaultChecks;
        if (s1PlaceWindow()) ++placeFaultChecks;
        if (scenario=="route-task-monitor") {
            if (taskEntryWindow()) ++entryFaultChecks;
            if (taskReturnWindow()) ++returnFaultChecks;
        }
        if (scenario=="route-task-fault" && !taskGuardTriggered && taskReturnWindow()) {
            taskGuardTriggered=true;
            return true; // Even a single fault must stop before another command.
        }
        return scenario == "startup-fault" || (scenario == "fault" && commands > 1)
            || (scenario == "switch-fault" && mode != flexiv::IDLE)
            || (scenario == "enable-fault" && enabled)
            || (scenario == "enable-race" && samples >= 5);
    }
    bool isEstopReleased() const {
        return scenario != "estop" && !(scenario=="route-task-estop" && taskEntryWindow());
    }
    bool isOperational() const {
        // 2026-12-18 16:54:24, OPEN seq 5001 -> seq 5007 after_exchange.
        // The short fault cases inject just after POWER to cover both sides
        // of an exchange without first having to run the whole trajectory.
        const bool release=scenario=="route-task-recheck-release";
        if (mode!=flexiv::IDLE && persistentWork && taskWrites==(release ? 4 : 1) &&
                scenario.rfind("route-task-recheck-",0)==0) {
            ++handoffReads;
            const bool onOpen=scenario=="route-task-recheck-io" || scenario=="route-task-recheck-stale" ||
                              scenario=="route-task-recheck-cancel";
            const int first=release ? 12 : scenario=="route-task-recheck-before" ? 1 : onOpen ? 34 : 2;
            if (handoffReads==first || (scenario=="route-task-recheck-persistent" && handoffReads>first) ||
                (scenario=="route-task-recheck-repeat" && handoffReads==first+2) ||
                (scenario=="route-task-recheck-again" && handoffReads==first+4)) return false;
        }
        if (scenario=="route-task-monitor" && (taskEntryWindow() || taskReturnWindow())) {
            ++movingReadyChecks;
            return false;
        }
        if (mode!=flexiv::IDLE && (scenario=="route-task-switch-not-ready" ||
                (scenario=="route-task-boundary-not-ready" && persistentWork))) return false;
        if (liftLostOperational()) return false;
        if (releaseTool()) return enabled && releaseSamples>=10;
        if (enabled && releaseSpike()) {
            if (scenario=="enable-stack9-first-ready") return releaseSamples>=7;
            if (scenario=="enable-stack9-ready-loss") return releaseSamples!=8 && releaseSamples>=7;
            return releaseSamples>=10;
        }
        if (scenario != "disabled" && scenario.rfind("enable-",0) != 0) return true;
        return enabled && scenario != "enable-stuck" && Clock::now() >= operationalAt;
    }
    bool isRecoveryState() const {
        return scenario == "recovery" || (scenario=="route-task-recovery" && taskEntryWindow());
    }
    void enable() {
        require(!stationOpening,"enable_during_home_open");
        require(!enabled && !isOperational() && !isFault() && isStopped() && !isBusy(),
                "invalid_enable");
        enabled = true;
        if (scenario=="enable-route-over-after") tcp[0]+=.0021;
        if (scenario=="enable-route-measured-drift") tcp[0]+=.006;
        if (switchRecordingOnEnable()) tcp=settledRecording();
        if (scenario=="enable-route-measured-230151-drift") tcp[0]+=.0051;
        operationalAt = Clock::now()+80ms;
        require(scenario != "enable-throws", "enable_failed");
    }
    flexiv::Mode getMode() {
        if (scenario=="route-task-recheck-mode" && handoffReads==2) return flexiv::UNKNOWN;
        // The device stopped moving, but its mode never returned to IDLE.
        if (scenario=="stop-poll-mode" && activeSamples && mode==flexiv::IDLE)
            return flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE;
        if ((scenario=="route-task-monitor" && (taskEntryWindow() || taskReturnWindow())) ||
            parkTurnWindow() || s1PlaceWindow()) {
            ++movingModeChecks;
            return flexiv::UNKNOWN;
        }
        if (!modeLossObserved && mode!=flexiv::IDLE &&
            (scenario=="route-task-switch-mode" ||
             (scenario=="route-task-boundary-mode" && persistentWork))) {
            modeLossObserved=true;
            return flexiv::UNKNOWN;
        }
        // A transient mode change must be retained even if the diagnostic
        // second read already reports the requested mode again.
        if (transientModeLoss) {
            transientModeLoss = false;
            modeLossObserved = true;
            return scenario=="route-work-unknown" ? flexiv::UNKNOWN : flexiv::IDLE;
        }
        return mode;
    }
    flexiv::RobotInfo info() const {
        flexiv::RobotInfo info;
        info.serialNum = scenario == "wrong-id" ? "other" : "Rizon 4-EXAMPLE";
        info.DOF = 7;
        return info;
    }
    void getRobotStates(flexiv::RobotStates& s) {
        ++samples;
        // pick_20261216_153914_644984 station_02: one UNKNOWN read during
        // the traverse, then normal mode on the diagnostic reread.
        if (scenario=="route-work-unknown" && commands && tcp[0]>=.60967 && !modeLossObserved)
            transientModeLoss=true;
        if (wrenchTriggered && scenario=="stack-wrench-partial")
            throw std::runtime_error("fixture_feedback_unavailable");
        if (liftLostOperational() && scenario=="stack-operational-loss-partial")
            throw std::runtime_error("fixture_feedback_unavailable");
        // Fixture joint telemetry has no kinematic meaning. Never use it as the route.
        s.q.assign(7,0.);
        if (!commands && (entry132118() || scenario=="route-measured-132118-near30" ||
                          scenario=="route-measured-132118-over30"))
            s.q={-.31198233366012573,-.10661894083023071,-.24422504007816315,2.483793258666992,
                 .03778283670544624,1.025349736213684,-.09672810137271881};
        if (reviewedEntry() && !commands) {
            s.q={-.1985142082,-.09519681334,-.3697156608,2.49465394,
                 .04093016684,1.032811642,-.1209109277};
            if (usesSettledRecording() && scenario!="route-measured-230151-cross")
                s.q={-.2002037764,-.09435988218,-.3682327569,2.493693113,
                     .05257419124,1.026765943,-.1151799113};
            if (scenario=="route-measured-232321")
                // Last synchronized IDLE q (seq 274). Any later q change is synthetic.
                s.q={-.200203150510788,-.09436065703630447,-.3682308495044708,
                     2.493691205978394,.05257103592157364,1.026765942573547,-.1151778027415276};
            if (mode!=flexiv::IDLE) {
                const double offset=.251*std::acos(-1.)/180.;
                if (scenario=="route-measured-230151-switch" || scenario=="route-measured-232321" ||
                    (scenario=="route-measured-230151-transient" && activeSamples==0) ||
                    (scenario=="route-measured-230151-review-drift" && activeSamples>=44))
                    s.q[4]+=offset;
                if (scenario=="route-measured-230151-jitter")
                    s.q[4]+=(activeSamples%2 ? offset : -offset);
            }
            if (scenario=="route-measured-222945-joints" ||
                    (scenario=="enable-route-measured-222945-release" && enabled) ||
                    (scenario=="route-measured-222945-switch" && mode!=flexiv::IDLE))
                s.q[2]+=.251*std::acos(-1.)/180.;
        }
        if (recovery()) {
            // No q on either failed preflight. Use 21:49 entry seq 7 as an
            // independent, frozen near-park joint fixture, never a commanded q.
            s.q={-.3137535154819489,-.08692307025194168,-.1603315621614456,
                 2.41068434715271,-.01969458535313606,.8864141702651978,.533774197101593};
            if (scenario=="route-recover-joint" || (scenario=="route-recover-joint-late" && commands>1))
                s.q[6]=.530290544+2.01*std::acos(-1.)/180.;
        }
        if (scenario=="joint-missing") s.q.pop_back();
        if (scenario=="joint-nan") s.q[5]=std::numeric_limits<double>::quiet_NaN();
        // Live seq 318 and 319. Recovery after three samples is synthetic.
        if (replayInward() && !commands) {
            tcp={.6987499912513219,-.0403376834173553,.10322744420965416,
                 .00165178140889983,.4124864416208341,.9109622408748823,-.00005289019197955207};
            if (mode!=flexiv::IDLE && (activeSamples<3 || scenario=="inward-persistent"))
                tcp={.6989410078750024,-.04023519319229668,.10302442370691905,
                     .0019371958384907127,.41255741182251426,.9109294165186385,-.00047680562570391626};
        }
        if (scenario.rfind("route-work-",0)==0 && !commands) {
            // 2026-12-15 21:49:53, station_01/entry seq 7, RDK wxyz.
            // The rejected sample was not recorded. Synthesize it by applying
            // the first switch's rotation (home seq 81 -> 82) again at fixed XYZ.
            // Home error goes from 0.197 to 0.269 degrees, then recovers
            // unless explicitly held outside the 0.25 degree gate.
            tcp={.3164678141464855,-.29214786708860613,.12637439437055392,
                 -.01037730361879285,.47711270687246377,.8786973290835826,-.012115294953575408};
            if (mode!=flexiv::IDLE && (activeSamples<3 || scenario=="route-work-persistent")) {
                tcp[3]=-.01073910088537317;
                tcp[4]=.4772893912628237;
                tcp[5]=.8785903971184452;
                tcp[6]=-.012586611592871142;
            }
        }
        if (stack9Release() && enabled && mode==flexiv::IDLE) {
            ++releaseSamples;
            if ((scenario=="enable-stack9-shift" || scenario=="enable-stack9-spike") && releaseSamples<=24) {
                // Synthetic short route with the approximate 3 mm / 0.51 deg
                // difference between the two Dec 14 sessions.
                tcp[0] += .003/24;
                const double k=.51*3.141592653589793/(360*24);
                const double w=tcp[3], x=tcp[4], y=tcp[5], z=tcp[6];
                tcp[3]=std::cos(k)*w-std::sin(k)*z;
                tcp[4]=std::cos(k)*x-std::sin(k)*y;
                tcp[5]=std::cos(k)*y+std::sin(k)*x;
                tcp[6]=std::cos(k)*z+std::sin(k)*w;
            }
            if (scenario=="enable-stack9-shift-over" && releaseSamples==5) tcp[0]+=.006;
            if (scenario=="enable-stack9-route" && releaseSamples==4) tcp[0]-=.002;
            if (scenario=="enable-stack9-unsteady") tcp[0]+=(releaseSamples%2 ? .001 : -.001);
        }
        s.tcpPose = s.flangePose = tcp;
        // Inject one lateral deviation in a moving sample only, before
        // computing the synthetic flange. Both axes are below 6 mm.
        if (commands==3 && (scenario=="route-measured-134300-xy-below" ||
                            scenario=="route-measured-134300-xy-limit")) {
            const double radius=scenario=="route-measured-134300-xy-limit" ? .006 : .00599;
            s.tcpPose[0]+=.6*radius;
            s.tcpPose[1]-=.8*radius;
            s.flangePose=s.tcpPose;
        }
        if (stationOpening && ioWrites==1 && scenario=="route-task-home-open-drift") {
            s.tcpPose[0]+=.003;
            s.flangePose[0]+=.003;
        }
        auto& f = s.flangePose;
        double tiltDeg=0.;
        if (persistentWork && scenario=="route-task-tilt") {
            // Inject only inside the first three real translations. Exercise
            // the second read alone on the traverse and loaded lift, and
            // the first read alone on the descent. No target is disturbed.
            ++readsSinceSend;
            const bool vertical=std::abs(tcp[0]-.345493611535)<1.e-6 &&
                                .1365<tcp[2] && tcp[2]<.1400;
            auto inject=[&](unsigned& reads) {
                // Put the peak between the first and last observations.
                constexpr std::array<double,3> offsets{.83,.91,.87};
                if (reads<offsets.size()) tiltDeg=offsets[reads++];
            };
            if (readsSinceSend==2 && taskEntryWindow()) inject(tiltReads[0]);
            if (readsSinceSend==1 && ioWrites==2 && vertical) inject(tiltReads[1]);
            if (readsSinceSend==2 && ioWrites==3 && vertical) inject(tiltReads[2]);
        }
        if (persistentWork && scenario=="route-task-tilt-end" && ioWrites==2 &&
                std::abs(tcp[0]-.345493611535)<1.e-10) tiltDeg=.83;
        if (tiltDeg!=0.) {
            // An initial 0.18 deg offset plus 0.83 deg feedback deviation
            // reaches 1.01 deg relative to the nominal work orientation.
            const double h=tiltDeg*std::acos(-1.)/360., a=std::cos(h), b=std::sin(h);
            f[3]=a*tcp[3]-b*tcp[6]; f[4]=a*tcp[4]-b*tcp[5];
            f[5]=a*tcp[5]+b*tcp[4]; f[6]=a*tcp[6]+b*tcp[3];
            s.tcpPose=f;
        }
        const bool longer = scenario == "long-tool";
        if (longer) {
            const double k = std::sqrt(.5);
            f[3] = k*(tcp[3]+tcp[6]);
            f[4] = k*(tcp[4]-tcp[5]);
            f[5] = k*(tcp[5]+tcp[4]);
            f[6] = k*(tcp[6]-tcp[3]);
        }
        const double w=f[3], x=f[4], y=f[5], z=f[6];
        const double dx = longer ? .03 : 0., dz = longer ? .30 :
            (scenario=="inward" || replayInward() || scenario=="keyboard" || scenario=="enable-keyboard"
             || scenario=="park" || scenario=="enable-park" || scenario=="park-away" || injectStackLoss() || speedScenario() || stack9Release() || stackWrench()
             || scenario=="park-via-home" || scenario=="enable-park-via-home" ||
                (fixedRoute() && scenario!="route-wrong-tool" && scenario!="route-recover-wrong-tool"
                              && scenario!="route-measured-wrong-tool")
             || scenario.rfind("keyboard-",0)==0 || scenario=="inward-tcp-over" || scenario.rfind("home-first",0)==0) ? .20 : .10;
        // Independent rotation-matrix reconstruction of the physical flange.
        f[0] -= dx*(1-2*(y*y+z*z)) + dz*2*(x*z+w*y);
        f[1] -= dx*2*(x*y+w*z) + dz*2*(y*z-w*x);
        f[2] -= dx*2*(x*z-w*y) + dz*(1-2*(x*x+y*y));
        if (!commands && (scenario=="route-measured-190242" || scenario.rfind("route-measured-190300",0)==0))
            f={.700043261051178,.2468680590391159,.27724623680114746,-.001035987302148134,
               .41186589759758685,.9112437534956828,.00048045972081255643};
        if (!commands && scenario=="route-measured-190300-raised") f[2]+=.060;
        if (!commands && entry132118())
            f={.28567492961883545,-.3086315393447876,.30649369955062866,
               .012165335057437795,.24421025913852223,.9696273247856013,-.00601705771571043};
        if (!commands && entry134300()) replay134300(s);
        if (!commands && reviewedEntry()) {
            // For perturbed poses keep the synthetic flange reconstructed above.
            // Otherwise use the measured, time-paired flange for each recording.
            if (scenario=="route-measured-232321" && mode!=flexiv::IDLE)
                f={.2857610583305359,-.31219789385795593,.3085172772407532,
                   .015087719905973908,.24737632109471377,.9687714512042925,-.0076936208129368576};
            else if (usesSettledRecording()) {
                if (scenario!="enable-route-measured-230151-drift" || !enabled)
                    f={.28536733984947205,-.31232088804244995,.3087479770183563,
                       .01528394129127264,.24711667001247406,.9688379764556885,-.007261679042130709};
            } else if (scenario!="route-measured-222945-position" && scenario!="enable-route-measured-230151-shift")
                f={.28675293922424316,-.31281453371047974,.309476375579834,
                   .016126537695527077,.23939667642116547,.9707241058349609,-.011127840727567673};
        }
        if (commands && mode!=flexiv::IDLE && scenario.rfind("route-measured-190300-",0)==0) {
            // Hold at the top of the lift. Four two-read arrival cycles have
            // passed by read 16, but the extra stationary window is still open.
            if (tcp[1]>.247 && std::abs(tcp[2]-.160)<1.e-10) {
                ++readsSinceSend;
                if (scenario=="route-measured-190300-unstable" && readsSinceSend==16) {
                    s.tcpPose[0]+=.0008;
                    f[0]+=.0008;
                }
            }
            // A false feedback jump just into VIA_WORK is >600 mm from
            // the lift anchor but <600 mm from the initial low S1 pose.
            if (tcp[1]>.240 && tcp[1]<.245) {
                if (scenario=="route-measured-190300-tcp-over") s.tcpPose[2]-=.601;
                if (scenario=="route-measured-190300-flange-over") f[2]-=.601;
            }
        }
        s.extWrenchInBase.assign(6, 0.);
        s.tcpVel.assign(6, 0.);
        if (handoffReads==2 && scenario=="route-task-recheck-force")
            s.extWrenchInBase[0]=10.;
        if (handoffReads==35 && scenario=="route-task-recheck-stale")
            std::this_thread::sleep_for(155ms);
        if (handoffReads==35 && scenario=="route-task-recheck-cancel")
            std::raise(SIGINT);
        if (handoffReads==3) {
            if (scenario=="route-task-recheck-speed") s.tcpVel[0]=.016;
            if (scenario=="route-task-recheck-drift") s.tcpPose[0]+=.0008;
            if (scenario=="route-task-recheck-timeout") std::this_thread::sleep_for(50ms);
        }
        if (scenario=="route-task-recheck-release" && handoffReads>=11 && handoffReads<=15 &&
                std::abs(tcp[0]-.520014933854)<1.e-8 && std::abs(tcp[2]-.026471956638)<1.e-8) {
            // Recorded seq 5007 before-stop feedback in RDK wxyz. Subsequent
            // healthy samples and the remainder of this task are synthetic.
            s.tcpPose={.5204188227653503,.24675150215625763,.02593061700463295,
                       .0006484995828941464,.4118678867816925,.9112428426742554,.000938721583224833};
            s.flangePose={.5200278162956238,.2465161830186844,.2259300947189331,
                          .0006484995828941464,.4118678867816925,.9112428426742554,.000938721583224833};
            s.tcpVel={-.0001993909973,-.0005287026288,.0001325689955,-.002923797816,-.000860812434,-.001681810594};
            s.extWrenchInBase={-.1369796657,-.0524521878,-.5237379956,.0450701694,-.2940420559,.0177484502};
            s.extWrenchInTcp={.0513485260,-.1386523843,.5234071016,-.2505016029,-.1604112834,-.0180062596};
        }
        // Synthetic tool-channel errors. Affect only the returned feedback,
        // never the commanded trajectory or the internal TCP.
        if (persistentWork && (scenario.rfind("route-task-tool-",0)==0 ||
                               scenario=="enable-route-park-tool-return")) {
            const bool arrival=scenario=="route-task-tool-arrival" &&
                ioWrites==2 && std::abs(tcp[0]-.345493611535)<1e-10;
            const bool returning=scenario=="enable-route-park-tool-return" && ioWrites==4 &&
                tcp[1]<-.04 && tcp[2]>.14;
            const bool departing=taskEntryWindow() && scenario!="route-task-tool-arrival" &&
                                 scenario!="enable-route-park-tool-return";
            if (arrival || returning || departing) {
                ++toolReads;
                if (arrival || returning || toolReads==2 || scenario=="route-task-tool-persistent") {
                    ++toolInjections;
                    if (scenario=="route-task-tool-angle") {
                        const double h=.06*std::acos(-1.)/360., a=std::cos(h), b=std::sin(h);
                        // Rotate about the reported TCP so the 200 mm lever
                        // does not also introduce a translational discrepancy.
                        s.tcpPose[3]=a*w-b*z; s.tcpPose[4]=a*x-b*y;
                        s.tcpPose[5]=a*y+b*x; s.tcpPose[6]=a*z+b*w;
                    } else f[0]+=.00025;
                }
                if (scenario=="route-task-tool-force" && toolReads==3)
                    s.extWrenchInBase[0]=10.;
            }
        }
        if (releaseTool()) {
            // Use the logged 15:38:54 peak norms on non-operational read 7.
            // The mismatch magnitude, velocity directions and recovery are synthetic.
            if (enabled && mode==flexiv::IDLE) ++releaseSamples;
            if (releaseSamples==7) {
                s.tcpVel[0]=.02561836851;
                s.tcpVel[3]=.06843631833;
                if (scenario=="enable-route-measured-tool-force") s.extWrenchInBase[2]=11.;
                if (scenario=="enable-route-measured-tool-drift") f[0]+=.006;
            }
            if (scenario=="enable-route-measured-tool-speed" && releaseSamples==10) {
                s.tcpVel[0]=.02561836851;
                s.tcpPose[0]+=.00025;
            }
            if (scenario=="enable-route-measured-tool-preflight" || releaseSamples==7 ||
                (scenario=="enable-route-measured-tool-persistent" && releaseSamples>=7))
                s.tcpPose[0]+=.00025;
        }
        if (stack9Release() && enabled && mode==flexiv::IDLE) {
            if (scenario=="enable-stack9-shift" && releaseSamples<=24) s.tcpVel[0]=.008;
            // Dec 14 18:31:28 measured norms. Readiness timing is synthetic.
            // Exercise both the sample before exchange and the second one.
            if (releaseSpike() && (releaseSamples==7 || releaseSamples==8) &&
                    !(scenario=="enable-stack9-ready-loss" && releaseSamples==7)) {
                s.tcpVel[0]=.03526559;
                s.tcpVel[3]=.08515937;
            }
            if (scenario=="enable-stack9-spike" && releaseSamples>=10 && releaseSamples<=24)
                s.tcpVel[0]=.008;
            if (scenario=="enable-stack9-bad-velocity" && releaseSamples==1)
                s.tcpVel[3]=std::numeric_limits<double>::quiet_NaN();
            if (scenario=="enable-stack9-velocity" && releaseSamples==24) s.tcpVel[3]=.04;
            if (scenario=="enable-stack9-speed") s.tcpVel[0]=.016;
            if (scenario=="enable-stack9-force") s.extWrenchInBase[2]=11.;
            if (scenario=="enable-stack9-moving") s.tcpVel[0]=.004;
        }
        if (scenario=="home-first-delayed") {
            std::copy(delayedVelocity.begin(),delayedVelocity.end(),s.tcpVel.begin());
            const double measured=std::hypot(s.tcpVel[0],s.tcpVel[1],s.tcpVel[2]);
            peakFeedback=std::max(peakFeedback,measured);
            peakBrakingLag=std::max(peakBrakingLag,measured-latestSpeed);
        }
        if (scenario=="home-first-settle-speed" &&
            std::hypot(tcp[0]-.6984051861958523,tcp[1]+.04069468507627347,
                       tcp[2]-.14548415909660953)<1.e-11)
            s.tcpVel[2]=.015;
        if (speedScenario()) {
            // Test measured speed independently of the planner. These windows
            // lie inside the plateaus of the 120 mm lift and 100 mm traverse.
            const double dx=tcp[0]-.6985918879508972, dz=tcp[2]-.10345160961151123;
            const double sign=rising ? 1. : -1.;
            if (dz>.008 && dz<.014) {
                sampledSlow=true;
                s.tcpVel[2]=sign*(scenario=="stack-speed-low-limit" ? (stack9SessionActive ? .060 : .030) :
                                  scenario=="stack-speed-below" ? .0599 : .020);
            } else if (scenario=="stack-speed-blend" && dz>.023 && dz<.025) {
                s.tcpVel[2]=.070;
            } else if (dz>.060 && dz<.070) {
                sampledFast=true;
                s.tcpVel[2]=sign*(scenario=="stack-speed-high-limit" ? (stack9SessionActive ? .120 : .060) :
                                  scenario=="stack-speed-below" ? .1199 : .080);
                if (scenario=="stack-speed-angular") s.tcpVel[3]=.08;
            } else if (dx>.042 && dx<.058) {
                sampledAcross=true;
                s.tcpVel[0]=scenario=="stack-speed-across-over" ? .1201 : .080;
            }
        }
        if (injectStackLoss() || scenario=="home-first-mode-loss") {
            s.dq.assign(7,.01);
            s.tau.assign(7,2.);
            s.tauExt.assign(7,.5);
            s.extWrenchInBase={1.,2.,3.,.1,.2,.3};
        }
        if (stackWrench() || scenario=="home-first-wrench") {
            // Inject on one read only. A second read cannot recover the
            // offending sample, even if issued before the device stop.
            s.dq.assign(7,.01);
            s.tau.assign(7,2.);
            s.tauExt.assign(7,.5);
            s.extWrenchInTcp.assign(6,0.);
            const bool descending = stackWrench() && tcp[2]<.10245160961151123;
            const bool entering = scenario=="home-first-wrench" && commands>1;
            const bool after = scenario=="stack-wrench-torque";
            // Ten local two-read cycles with no further commands. A blocked
            // host must not prevent new force readings or the resulting trip.
            const bool paused = scenario=="stack-wrench-while-paused" &&
                                commands>0 && ++readsSinceSend>=20;
            if (!wrenchTriggered && (descending || entering || paused) && ++wrenchReads==(after ? 2 : 1)) {
                wrenchTriggered = true;
                if (after) {
                    s.extWrenchInBase[5]= -1.5;
                    s.extWrenchInTcp[5]=1.5;
                } else {
                    s.extWrenchInBase={6.,-8.,0.,0.,0.,0.};
                    s.extWrenchInTcp={-8.,6.,0.,0.,0.,0.};
                    if (scenario=="stack-wrench-partial") {
                        s.extWrenchInBase[3]=1.6;
                        s.extWrenchInTcp[4]=1.6;
                    }
                }
            }
        }
        if ((scenario == "cold" && samples <= 2) || scenario == "stuck-cold")
            s.tcpPose = s.flangePose = {0,0,0,1,0,0,0};
        if (scenario == "moving" || (scenario == "enable-moving" && enabled))
            s.tcpVel[0] = .004;
        if (mode != flexiv::IDLE) {
            ++activeSamples;
            if (scenario=="route-measured-134300-force" && activeSamples==19)
                s.extWrenchInBase[0]=10.1;
            if (scenario=="route-measured-230151-busy") s.tcpVel[0]=.004;
            if (scenario == "switch-deviation") s.flangePose[0] += .0021;
            if (scenario == "switch-late" && activeSamples == 6) s.flangePose[0] += .0021;
            if (scenario == "switch-unstable" && activeSamples == 6) {
                s.flangePose[0] += .0008;
                s.tcpPose[0] += .0008;
            }
            if (scenario == "route-work-unstable" && activeSamples == 4) {
                s.flangePose[0] += .0008;
                s.tcpPose[0] += .0008;
            }
            if (scenario == "route-work-force" && activeSamples == 4)
                s.extWrenchInBase[2] = 11.;
            if (scenario == "switch-tcp-only") s.tcpPose[0] += .0021;
            if (scenario == "switch-speed") s.tcpVel[1] = .016;
            if (scenario == "switch-force") s.extWrenchInBase[0] = 10.1;
        }
        if (scenario == "nan") s.tcpPose[0] = std::numeric_limits<double>::quiet_NaN();
        if (scenario == "short") s.flangePose.resize(4);
        if (commands > 1) {
            // Reproduce the magnitude of the Dec 9 stop on a shortened ALIGN.
            // Feedback catches up before the endpoint. Also inject a transient
            // rotational lag so both in-flight pose comparisons are exercised.
            if (scenario=="align-catchup" && tcp[0]>.425 && tcp[0]<.430) {
                for (auto* measured : {&s.tcpPose,&s.flangePose}) {
                    (*measured)[0] -= .00195836;
                    (*measured)[1] += .00043085;
                    (*measured)[2] -= .00011858;
                    const auto q=*measured;
                    const double a=.65*std::acos(-1.)/180., c=std::cos(a), k=std::sin(a);
                    (*measured)[3]=c*q[3]-k*q[4];
                    (*measured)[4]=c*q[4]+k*q[3];
                    (*measured)[5]=c*q[5]-k*q[6];
                    (*measured)[6]=c*q[6]+k*q[5];
                }
            }
            if (scenario == "align-sag") {
                // Fixed axial tracking residual similar to the 19:37 A run.
                s.tcpPose[2] -= .000462;
                s.flangePose[2] -= .000462;
            }
            if (scenario == "switch-transient" && commands <= 5) {
                // 1.25 mm relative to the locked pivot, but 2.536 mm relative
                // to the pre-switch flange. Do not feed this back into demand.
                s.tcpPose[2] -= .00125;
                s.flangePose[2] -= .00125;
            }
            if (scenario == "stage-residual") {
                // Residual magnitudes from the first 10 mm H segment, 2026-12-08.
                s.tcpPose[0] += .000421395;
                s.flangePose[0] += .000713081;
            }
            if (scenario == "turn-within") s.flangePose[0] += .000999;
            if (scenario == "turn-residual") {
                // Magnitudes at the 2026-12-08 V timeout, not a reconstructed trajectory.
                s.tcpPose[0] += .000695733;
                s.flangePose[0] += .001028726;
            }
            if (scenario == "turn-tcp-angle" || scenario == "turn-flange-angle") {
                // Isolate one orientation channel with a 0.30 deg rotation about base X.
                auto& p = scenario == "turn-tcp-angle" ? s.tcpPose : s.flangePose;
                const auto q = p;
                const double a = .15*std::acos(-1.)/180., c = std::cos(a), k = std::sin(a);
                p[3] = c*q[3]-k*q[4];
                p[4] = c*q[4]+k*q[3];
                p[5] = c*q[5]-k*q[6];
                p[6] = c*q[6]+k*q[5];
            }
            // Lag behind the last -Z command. Comparing to the unsent next
            // point would spuriously exceed 2 mm during this ramp.
            if (scenario == "tcp-within") s.tcpPose[2] += .001999;
            if (scenario == "tcp-over" || scenario=="inward-tcp-over") s.tcpPose[2] -= .002001;
            if (scenario == "keyboard-tcp-over-second" && activeSamples % 2 == 0) s.tcpPose[2] += .0021;
            if (scenario == "tcp-rotate") {
                s.tcpPose[3] = .01;
                s.tcpPose[4] = std::sqrt(.9999);
            }
            if (scenario == "align-residual") {
                // Approximate magnitudes for the last observed A cycle, 2026-12-08.
                s.tcpPose[0] += .001218;
                s.flangePose[0] += .001888;
            }
            if (scenario == "flange-envelope") s.flangePose[0] += .601;
            if (scenario == "turn-tcp-within") s.tcpPose[0] += .0015;
            if (scenario == "down-residual") {
                // Magnitudes at the 2026-12-08 D timeout, not a reconstructed trajectory.
                s.tcpPose[0] += .000692722;
                s.flangePose[0] += .001064652;
            }
            if (scenario == "force" || scenario=="route-force" || scenario=="route-recover-force")
                s.extWrenchInBase[2] = 11.;
            if (scenario == "torque") s.extWrenchInBase[4] = 1.6;
            if (scenario == "deviation") s.flangePose[0] += .0021;
            if (scenario == "rotate") {
                s.flangePose[3] = .1;
                s.flangePose[4] = std::sqrt(.99);
            }
        }
    }
    void setMode(flexiv::Mode m) {
        require(!stationOpening,"mode_change_during_home_open");
        require(isOperational() && isStopped(), "mode_before_enabled");
        require(m == flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE, "wrong_mode");
        if (scenario == "enable-transition" || scenario == "switch-slow")
            std::this_thread::sleep_for(1050ms);
        if (scenario == "switch-timeout") std::this_thread::sleep_for(5200ms);
        require(scenario != "switch-throws","switch_failed");
        if (scenario=="route-switch-over") tcp[0]+=.0007;
        if (scenario=="route-task-green-return" && ioWrites<=2) {
            // pick_20261217_201153_107827 station_01 LOCKED, in RDK wxyz.
            // No hardware input. All subsequent feedback is from the fixture.
            tcp={.31601375341415405,-.29203909635543823,.1423717588186264,
                 .00037849421382114666,.4119415036081654,.9112092965186489,.001293168652018001};
        }
        if (scenario=="route-measured-switch-drift") tcp[0]+=.0021;
        if (scenario=="route-measured-232321")
            tcp={.29084640741348267,-.3166721761226654,.10863201320171356,
                 .015087719905973908,.24737632109471377,.9687714512042925,-.0076936208129368576};
        if (scenario=="route-recover-shift") {
            // Synthetic switch shift based on the observed difference between
            // two earlier recordings. No live feedback during recovery exists.
            tcp[0]+=.00037646;
            tcp[1]-=.00016657;
            tcp[2]-=.00042224;
        }
        if (scenario=="route-recover-switch-over") tcp[0]+=.0017;
        if (scenario == "switch-offset" || scenario == "switch-transient") {
            // Rigid shift measured across the 19:40 mode change. The flange
            // is reconstructed from this shifted TCP for all later samples.
            tcp[0] += .000632;
            tcp[1] -= .000008;
            tcp[2] -= .001206;
        }
        mode = m;
    }
    void sendCartesianMotionForce(const std::vector<double>& pose) {
        if (!commands && (entry132118() || entry134300())) {
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now().time_since_epoch()).count();
            std::cout << R"(PK TRACE {"event":"FIXTURE_FIRST_SEND","seq":0,"guest_ns":)"
                      << ns << R"(,"io_writes":)" << ioWrites << "}" << std::endl;
        }
        require(!stationOpening,"motion_during_home_open");
        if (scenario=="route-task-send-error" && taskEntryWindow())
            throw flexiv::LogicException("fixture_send_mode_rejected");
        require(!taskGuardTriggered,"motion_after_task_fault");
        require(!liftLostOperational(),"unexpected_motion_after_operational_loss");
        require(!modeLossObserved,"unexpected_motion_after_mode_loss");
        require(pose.size() == 7, "invalid_target");
        double dot = 0;
        for (int i=3;i<7;++i) dot += pose[i]*tcp[i];
        require(std::abs(dot) >= std::cos(.08001*3.141592653589793/360), "oversized_turn");
        const double maxStep = stack9SessionActive ? .000401 : .000201;
        require(std::hypot(pose[0]-tcp[0], pose[1]-tcp[1], pose[2]-tcp[2]) < maxStep,
                "oversized_step");
        if (scenario=="route-task-green-return" && ioWrites==6 &&
                pose[1]<.244557512235-1.e-9) {
            // Independent SLERP check on every synthetic return send,
            // including the two 5 ms ramps around the stationary midpoint.
            const double s=(.244557512235-pose[1])/(.244557512235+.2919904885344351);
            const Vec start{.00037849421382114666,.4119415036081654,.9112092965186489,.001293168652018001};
            const Vec goal{.0007662099877919922,.4113519899581298,.911473835443835,.002097756193219379};
            double cosine=0.;
            for (int j=0;j<4;++j) cosine+=start[j]*goal[j];
            const double a=std::acos(cosine);
            for (int j=0;j<4;++j) {
                const double q=(std::sin((1.-s)*a)*start[j]+std::sin(s*a)*goal[j])/std::sin(a);
                require(std::abs(pose[j+3]-q)<1.e-9,"fixture_home_slerp");
            }
        }
        if (scenario=="home-first-mode-loss" && std::abs(pose[4]-tcp[4])>1e-8)
            transientModeLoss = true; // Only during the turn, after the translation.
        if (speedScenario()) rising=pose[2]>tcp[2];
        if (scenario=="home-first-delayed") {
            // Delay the finite difference by twenty 5 ms profile increments.
            // Both state reads in the same cycle must see the same sample.
            auto& step=velocityHistory[commands%velocityHistory.size()];
            delayedVelocity=step;
            for (int i=0;i<3;++i) step[i]=(pose[i]-tcp[i])/.005;
            latestSpeed=std::hypot(step[0],step[1],step[2]);
        }
        if (scenario=="stack-speed-nominal") sentPoints.push_back({pose[0],pose[1],pose[2]});
        readsSinceSend=0;
        ++commands;
        tcp = pose;
    }
    void writeDigitalOutput(unsigned port, bool high) {
        require(!taskGuardTriggered,"io_after_task_fault");
        if (stationOpening) {
            require(fixedRoute() && !persistentWork && mode==flexiv::IDLE,"home_open_outside_idle");
            require((ioWrites==0 && port==1 && high) || (ioWrites==1 && port==8 && !high),
                    "unexpected_home_open_io");
            if (scenario=="route-task-home-open-failed" && port==8)
                throw std::runtime_error("fixture_home_open_failed");
            ++ioWrites;
            std::cout << R"(PK TRACE {"event":"FIXTURE_OPEN_IO","seq":0,"io_writes":)" << ioWrites
                      << ",\"port\":" << port << ",\"high\":" << int(high) << "}" << std::endl;
            return;
        }
        require(!fixedRoute() || persistentWork,"unexpected_route_io");
        require(scenario.find("inward")==std::string::npos,"unexpected_inward_io");
        require(mode == flexiv::NRT_CARTESIAN_MOTION_FORCE_BASE, "io_before_start");
        require((port == 1 && high) || port == 8, "wrong_port");
        if (scenario == "io-failure") throw std::runtime_error("write_failed");
        if (persistentWork) ++taskWrites;
        ++ioWrites;
        if (injectStackLoss() && port==8 && high)
            lossHeight=tcp[2]+.001; // Trip 1 mm into the loaded ascent in the short fixture.
    }
    void reportRouteIO() const {
        std::cout << R"(PK TRACE {"event":"FIXTURE_ROUTE_IO","seq":0,"io_writes":)"
                  << ioWrites << "}" << std::endl;
    }
    void stop() {
        require(scenario != "stop-fails", "stop_failed");
        if (scenario=="route-task-send-error" && taskEntryWindow())
            throw flexiv::ExecutionException("stop rejected: \"unknown\"\\mode\nfixture");
        mode = flexiv::IDLE;
        if (scenario=="route-task-monitor")
            std::cout << "PK FIXTURE_MONITOR " << entryFaultChecks << ' ' << returnFaultChecks
                      << ' ' << movingReadyChecks << ' ' << movingModeChecks << std::endl;
        if (scenario=="route-park-turn-monitor")
            std::cout << "PK FIXTURE_TURN_MONITOR " << turnFaultChecks << ' ' << movingModeChecks << std::endl;
        if (scenario=="enable-route-park-mode-s1" && (movingModeChecks || placeFaultChecks))
            std::cout << R"(PK TRACE {"event":"FIXTURE_S1_MODE_WINDOW","seq":0,"mode_reads":)"
                      << movingModeChecks << R"(,"fault_reads":)" << placeFaultChecks << "}" << std::endl;
        if (toolInjections)
            std::cout << R"(PK TRACE {"event":"FIXTURE_TOOL_SAMPLES","seq":0,"injections":)"
                      << toolInjections << "}" << std::endl;
        if (fixedRoute()) {
            reportRouteIO();
            std::cout << std::setprecision(17) << "PK FIXTURE_ROUTE sends=" << commands
                      << " io_writes=" << ioWrites << " tcp=";
            for (size_t i=0;i<tcp.size();++i) std::cout << (i ? "," : "") << tcp[i];
            std::cout << std::endl;
        }
        if (scenario=="park" || scenario=="stack-wrench-while-paused")
            std::cout << "PK FIXTURE_SENDS " << commands << std::endl;
        for (const auto& p:sentPoints)
            std::cout << std::setprecision(17) << "PK FIXTURE_POINT " << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
        if (speedScenario())
            std::cout << "PK FIXTURE_SPEED slow=" << int(sampledSlow) << " fast=" << int(sampledFast)
                      << " across=" << int(sampledAcross) << std::endl;
        if (scenario=="home-first-delayed")
            std::cout << "PK FIXTURE_DELAY peak_mm_s=" << 1000.*peakFeedback
                      << " braking_lag_mm_s=" << 1000.*peakBrakingLag << std::endl;
        if (injectStackLoss() || scenario=="home-first-mode-loss" || stackWrench() || scenario=="home-first-wrench")
            std::cout << "PK FIXTURE_STOP io_writes=" << ioWrites << std::endl;
    }
};
