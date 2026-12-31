// Bake-off runner for Tracktion Engine. Reads commands from stdin: play, rec, stop, stat, quit. Prints JSON lines.
// tebench <play|rec|mon> <dir with t00.wav..> <tracks> <plugins> <latent every n, 0=none> <plugin dir> <device> <in ch> <threads, 0=auto>
#include <JuceHeader.h>
#include <iostream>
#include <thread>
namespace te = tracktion; using namespace std::literals; using namespace te::literals;
static int gThreads = 0;
struct Beh : te::EngineBehaviour { int getNumberOfCPUsToUseForAudio() override { return gThreads > 0 ? gThreads : te::EngineBehaviour::getNumberOfCPUsToUseForAudio(); }
    bool autoInitialiseDeviceManager() override { return false; } };
#include <chrono>
static double epoch() { return std::chrono::duration<double> (std::chrono::system_clock::now().time_since_epoch()).count(); }
struct Poll : juce::Timer { std::function<void()> f; void start (std::function<void()> g) { f = g; startTimer (20); } void timerCallback() override { f(); } };
struct App : juce::JUCEApplicationBase {
    const juce::String getApplicationName() override { return "tebench"; } const juce::String getApplicationVersion() override { return "1"; }
    bool moreThanOneInstanceAllowed() override { return true; } void anotherInstanceStarted (const juce::String&) override {} void suspended() override {} void resumed() override {} void systemRequestedQuit() override { quit(); }
    void unhandledException (const std::exception*, const juce::String&, int) override {}
    Poll poller; juce::File pdir; int step = 0, nchurn = 0; std::unique_ptr<te::Engine> engine; std::unique_ptr<te::Edit> edit; std::thread rd; juce::String mode; double loadMs = 0;
    static void say (const juce::String& s) { std::cout << s << std::endl; }
    void initialise (const juce::String& cl) override {
        auto a = juce::StringArray::fromTokens (cl, true); for (auto& s : a) s = s.unquoted();
        mode = a[0]; juce::File dir (a[1]); int nt = a[2].getIntValue(), np = a[3].getIntValue(), lat = a[4].getIntValue(); juce::File pd (a[5]); pdir = pd; auto dev = a[6]; int inCh = a[7].getIntValue(); gThreads = a[8].getIntValue();
        engine = std::make_unique<te::Engine> (std::make_unique<te::PropertyStorage> ("tebench"), std::make_unique<te::UIBehaviour>(), std::make_unique<Beh>());
        auto& dm = engine->getDeviceManager(); dm.initialise (inCh, 2); dm.setMidiDeviceScanIntervalSeconds (0);
        auto& jd = dm.deviceManager;
       #if JUCE_LINUX
        jd.setCurrentAudioDeviceType ("JACK", true);
       #endif
        auto s = jd.getAudioDeviceSetup(); s.outputDeviceName = dev; s.inputDeviceName = inCh > 0 ? dev : juce::String(); s.useDefaultInputChannels = s.useDefaultOutputChannels = false;
        s.outputChannels.clear(); s.outputChannels.setRange (0, 2, true); s.inputChannels.clear(); s.inputChannels.setRange (0, inCh, true); s.sampleRate = 48000;
        auto err = jd.setAudioDeviceSetup (s, true); if (err.isNotEmpty()) say ("{\"error\":\"" + err + "\"}");
        dm.enableOutputClipping (false); dm.dispatchPendingUpdates();
        auto t0 = juce::Time::getMillisecondCounterHiRes();
        edit = te::Edit::createEdit ({ .engine = *engine, .editState = te::createEmptyEdit (*engine), .editProjectItemID = {}, .numAudioTracks = (juce::uint32) nt, .defaultMasterVolumedB = 0.0f });
        edit->editFileRetriever = [this, dir] { return (mode == "play" ? dir : juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("terec")).getChildFile ("te.tracktionedit"); };
        auto tr = te::getAudioTracks (*edit);
        if (mode == "play") {
            for (int i = 0; i < nt; ++i) { auto f = dir.getChildFile (juce::String::formatted ("t%02d.wav", i)); te::AudioFile af (*engine, f);
                auto c = tr[i]->insertWaveClip (f.getFileName(), f, { { 0_tp, te::TimeDuration::fromSeconds (af.getLength()) }, 0_td }, false);
                if (c != nullptr) c->setUsesProxy (false); }
        } else {
            dm.setAllWaveInputsToNumChannels (1); dm.dispatchPendingUpdates();
            for (int k = 0; k < dm.getNumWaveInDevices(); ++k) { auto* w = dm.getWaveInDevice (k); std::cerr << "IN " << w->getName() << " en " << w->isEnabled() << "\n"; w->setEnabled (true); }
            dm.dispatchPendingUpdates(); edit->getTransport().ensureContextAllocated (true); int i = 0;
            for (auto* in : edit->getAllInputDevices()) if (in->getInputDevice().getDeviceType() == te::InputDevice::waveDevice && i < nt) {
                in->getInputDevice().setMonitorMode (mode == "mon" ? te::InputDevice::MonitorMode::on : te::InputDevice::MonitorMode::off);
                if (auto* wd = dynamic_cast<te::WaveInputDevice*> (&in->getInputDevice())) wd->setBitDepth (32);
                auto r = in->setTarget (tr[i]->itemID, true, nullptr, 0); in->setRecordingEnabled (tr[i]->itemID, true); ++i; }
            say ("{\"inputs\":" + juce::String (i) + "}");
        }
        if (np > 0) {
            engine->getPluginManager().initialise(); juce::VST3PluginFormat fmt; juce::OwnedArray<juce::PluginDescription> load, late;
            fmt.findAllTypesForFile (load, pd.getChildFile ("TTLoad.vst3").getFullPathName()); fmt.findAllTypesForFile (late, pd.getChildFile ("TTLate.vst3").getFullPathName());
            if (load.isEmpty() || late.isEmpty()) say ("{\"error\":\"no plugins\"}");
            for (auto* l : { &load, &late }) for (auto* d : *l) engine->getPluginManager().knownPluginList.addType (*d);
            for (int i = 0; i < np && ! load.isEmpty(); ++i) { auto& d = (lat > 0 && i % lat == 0) ? *late[0] : *load[0];
                auto pl = edit->getPluginCache().createNewPlugin (te::ExternalPlugin::xmlTypeName, d); if (pl == nullptr) continue;
                tr[i % nt]->pluginList.insertPlugin (pl, 0, nullptr); }
        }
        edit->getTransport().ensureContextAllocated (true); loadMs = juce::Time::getMillisecondCounterHiRes() - t0;
        juce::Timer::callAfterDelay (2500, [this] { int ok = 0; for (auto* t : te::getAudioTracks (*edit)) for (auto* p : t->pluginList) if (auto* e = dynamic_cast<te::ExternalPlugin*> (p)) { ok += e->getAudioPluginInstance() != nullptr; if (e->getAudioPluginInstance() == nullptr) say ("ERR " + e->getLoadError()); }
            auto* d = engine->getDeviceManager().deviceManager.getCurrentAudioDevice();
            say ("{\"ready\":true,\"load_ms\":" + juce::String (loadMs, 0) + ",\"device\":\"" + (d ? d->getName() : "none") + "\",\"block\":" + juce::String (d ? d->getCurrentBufferSizeSamples() : 0)
               + ",\"plugins_live\":" + juce::String (ok) + ",\"graph_latency\":" + juce::String (edit->getCurrentPlaybackContext() ? edit->getCurrentPlaybackContext()->getLatencySamples() : -1) + "}"); });
        rd = std::thread ([this] { std::string l; while (std::getline (std::cin, l)) { juce::String c (l); juce::MessageManager::callAsync ([this, c] { cmd (c.trim()); }); if (l == "quit") break; } });
    }
    void cmd (const juce::String& c) {
        auto& t = edit->getTransport(); auto& dm = engine->getDeviceManager();
        if (c == "play") { dm.restCPUStatistics(); t.setPosition (0_tp); t.play (false); say ("{\"playing\":true}"); }
        else if (c == "rec") { dm.restCPUStatistics(); t.setPosition (0_tp); t.record (false); say ("{\"recording\":" + juce::String (t.isRecording() ? "true" : "false") + "}"); }
        else if (c == "stat") { auto s = dm.getCPUStatistics(); say ("{\"xruns\":" + juce::String (dm.deviceManager.getXRunCount()) + ",\"cpu\":" + juce::String (dm.getCpuUsage(), 4) + ",\"pos\":" + juce::String (t.getPosition().inSeconds(), 4) + ",\"blk_avg_ms\":" + juce::String (s.meanSeconds * 1000, 4) + ",\"blk_max_ms\":" + juce::String (s.maximumSeconds * 1000, 4) + "}"); }
        else if (c == "stop") { t.stop (false, false); juce::String o ("{\"clips\":["); bool f = true;
            for (auto* tr : te::getAudioTracks (*edit)) for (auto* cl : tr->getClips()) if (auto* w = dynamic_cast<te::WaveAudioClip*> (cl)) { o << (f ? "" : ",") << "[\"" << w->getCurrentSourceFile().getFullPathName().replace ("\\", "/") << "\"," << juce::String (w->getPosition().getStart().inSeconds(), 9) << "," << juce::String (w->getPosition().getOffset().inSeconds(), 9) << "]"; f = false; }
            say (o + "]}"); }
        else if (c == "loop") { t.setLoopRange ({ 0_tp, 2_tp }); t.looping = true; say ("{\"loop\":true}"); }
        else if (c == "churn") { step = 0; nchurn = getenv ("CHURN") ? atoi (getenv ("CHURN")) : 40; churn(); }
        else if (c == "poll") { poller.start ([this] { if (auto* pc = edit->getCurrentPlaybackContext()) say ("P " + juce::String (pc->getPosition().inSeconds(), 6) + " " + juce::String (epoch(), 6)); }); say ("{\"poll\":true}"); }
        else if (c == "quit") quit();
    }
    te::Plugin::Ptr cp; te::AudioTrack::Ptr ct;
    void churn() {   // insert or remove a transparent plug-in and an empty track while playing; the sound must not change
        if (step >= nchurn) { say ("{\"churned\":" + juce::String (step) + "}"); return; }
        auto tr = te::getAudioTracks (*edit);
        switch (step++ % 4) {
            case 0: { static juce::OwnedArray<juce::PluginDescription> d; juce::VST3PluginFormat f; if (d.isEmpty()) { f.findAllTypesForFile (d, pdir.getChildFile ("TTLoad.vst3").getFullPathName()); engine->getPluginManager().initialise(); engine->getPluginManager().knownPluginList.addType (*d[0]); }
                      cp = edit->getPluginCache().createNewPlugin (te::ExternalPlugin::xmlTypeName, *d[0]); tr[(step * 7) % 64]->pluginList.insertPlugin (cp, 0, nullptr); break; }
            case 1: ct = edit->insertNewAudioTrack (te::TrackInsertPoint (nullptr, nullptr), nullptr); break;
            case 2: if (cp) cp->deleteFromParent(); cp = nullptr; break;
            case 3: if (ct) edit->deleteTrack (ct.get()); ct = nullptr; break; }
        juce::Timer::callAfterDelay (getenv ("CHURN") ? 100 : 200, [this] { churn(); });
    }
    void shutdown() override { if (rd.joinable()) rd.join(); edit = nullptr; engine = nullptr; }
};
START_JUCE_APPLICATION (App)
