// Bake-off runner for MAGDA's native engine. Same command line and stdin protocol as tebench.
#include <juce_core/juce_core.h>
#include <juce_events/juce_events.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <iostream>
#include <thread>
#include "api/device_api.hpp"
#include "api/magda_api.hpp"
#include "api/project_api.hpp"
#include "api/track_api.hpp"
#include "audio/io/AudioIOControl.hpp"
#include "core/ClipManager.hpp"
#include "core/Config.hpp"
#include "core/TrackManager.hpp"
#include "core/SourcePool.hpp"
#include "engine/AudioEngine.hpp"
#include "engine/PluginService.hpp"
#include "exec/BlockProfile.hpp"
#include <chrono>
struct Poll : juce::Timer { std::function<void()> f; void timerCallback() override { f(); } };
static void say (const juce::String& s) { std::cout << s << std::endl; }
int main (int argc, char** argv) {
    juce::ScopedJuceInitialiser_GUI init; juce::StringArray a (argv + 1, argc - 1);
    auto mode = a[0]; juce::File dir (a[1]); int nt = a[2].getIntValue(), np = a[3].getIntValue(), lat = a[4].getIntValue(); juce::File pd (a[5]); auto dev = a[6]; int nin = a[7].getIntValue();
    auto engine = magda::createDefaultAudioEngine ({ .headless = true }); if (! engine->initialize()) { say ("{\"error\":\"init\"}"); return 1; }
    auto* io = engine->getAudioIO(); auto backends = io->backendNames(); std::cerr << "backends " << backends.joinIntoString (",") << "\n";
    magda::AudioIOSettings s; s.backend = "JACK"; for (auto& b : backends) if (b.containsIgnoreCase ("jack")) s.backend = b.toStdString();
    std::cerr << "outs " << io->interfaceNames (s.backend, false).joinIntoString ("|") << " ins " << io->interfaceNames (s.backend, true).joinIntoString ("|") << "\n";
    auto pick = [&] (bool in) { for (auto& n : io->interfaceNames (s.backend, in)) if (n.containsIgnoreCase (dev)) return n.toStdString(); return dev.toStdString(); };
    s.outputInterface = pick (false); if (nin > 0) s.inputInterface = pick (true); s.sampleRate = 48000; s.outputChannels = { 0, 1 };
    for (int i = 0; i < nin; ++i) { s.inputChannels.push_back (i); s.inputMonoChannels.push_back (i); }
    auto err = io->apply (s); if (err.isNotEmpty()) say ("{\"error\":\"" + err + "\"}");
    auto t0 = juce::Time::getMillisecondCounterHiRes(); auto& api = engine->getMagdaApi(); auto& tm = magda::TrackManager::getInstance(); auto& cm = magda::ClipManager::getInstance();
    engine->setTempo (120.0); std::vector<magda::TrackId> tr;
    for (int i = 0; i < nt; ++i) { tr.push_back (api.tracks().createTrack ("T" + juce::String (i), magda::TrackType::Media)); std::cerr << (i == 0 ? "midi in <" + tm.getTrack (tr[0])->midiInputDevice + ">\n" : juce::String()); if (getenv ("NOMIDI")) tm.setTrackMidiInput (tr.back(), ""); }
    juce::AudioFormatManager fm; fm.registerBasicFormats();
    if (mode == "play") for (int i = 0; i < nt; ++i) { auto f = dir.getChildFile (juce::String::formatted ("t%02d.wav", i)); std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
            auto c = cm.createAudioClipBeats (tr[(size_t) i], 0.0, (double) r->lengthInSamples / r->sampleRate * 2.0, f.getFullPathName()); if (c == magda::INVALID_CLIP_ID) say ("ERR clip"); }
    else { auto names = io->channelNames (s.backend, s.inputInterface, true); std::cerr << "chans " << names.joinIntoString ("|") << "\n";
        for (int i = 0; i < nt; ++i) { tm.setTrackAudioInput (tr[(size_t) i], "In " + juce::String (i + 1)); tm.setTrackInputMonitor (tr[(size_t) i], mode == "mon" ? magda::InputMonitorMode::In : magda::InputMonitorMode::Off); if (mode == "rec") tm.setTrackRecordArmed (tr[(size_t) i], true);
            if (i < 2) std::cerr << "input " << tm.getTrack (tr[(size_t) i])->audioInputDevice << "\n"; } }
    int ok = 0;
    juce::String load, late;
    if (np > 0 || mode == "play") { auto& ps = magda::PluginService::getInstance(); juce::VST3PluginFormat fmt;
        for (auto n : { "TTLoad.vst3", "TTLate.vst3" }) { juce::OwnedArray<juce::PluginDescription> d; fmt.findAllTypesForFile (d, pd.getChildFile (n).getFullPathName()); for (auto* x : d) ps.knownList()->addType (*x); }
        for (auto& e : api.devices().getCatalog (magda::CatalogFormats::Every)) { if (e.name == "TTLoad") load = e.catalogId; if (e.name == "TTLate") late = e.catalogId; }
        for (int i = 0; i < np; ++i) ok += api.devices().addDevice (magda::ChainNodePath::trackLevel (tr[(size_t) (i % nt)]), (lat > 0 && i % lat == 0) ? late : load, 0) != magda::INVALID_DEVICE_ID; }
    double ms = juce::Time::getMillisecondCounterHiRes() - t0;
    juce::Timer::callAfterDelay (3000, [&] { auto st = io->status(); say ("{\"ready\":true,\"load_ms\":" + juce::String (ms, 0) + ",\"plugins_live\":" + juce::String (ok) + ",\"device\":\"" + st.interfaceName + "\",\"block\":" + juce::String (st.bufferSize) + ",\"rt_refused\":" + juce::String (st.realtimeRefused ? "true" : "false") + "}"); });
    int step = 0; magda::DeviceId cd = magda::INVALID_DEVICE_ID; magda::TrackId on = -1, ct = -1; std::function<void()> churn = [&] {
        static const int N = getenv ("CHURN") ? atoi (getenv ("CHURN")) : 40; if (step >= N) { say ("{\"churned\":40}"); return; }
        switch (step++ % 4) { case 0: on = tr[(size_t) (step * 7) % tr.size()]; cd = api.devices().addDevice (magda::ChainNodePath::trackLevel (on), load, 0); if (cd == magda::INVALID_DEVICE_ID) say ("ERR plug"); break;
            case 1: ct = api.tracks().createTrack ("X", magda::TrackType::Media); break;
            case 2: api.devices().removeDevice (magda::ChainNodePath::topLevelDevice (on, cd)); break;
            case 3: api.tracks().deleteTrack (ct); break; }
        juce::Timer::callAfterDelay (N > 40 ? 100 : 200, churn); };
    Poll poller; auto cmd = [&] (const juce::String& c) {
        if (c == "play") { engine->locate (0); engine->play(); say ("{\"playing\":true}"); }
        else if (c == "rec") { engine->locate (0); engine->setCountInMode (0); engine->record(); say ("{\"recording\":" + juce::String (engine->isRecording() ? "true" : "false") + "}"); }
        else if (c == "stat") { auto st = io->status(); say ("{\"xruns\":" + juce::String (st.xruns) + ",\"cpu\":" + juce::String (st.cpuUsage, 4) + ",\"pos\":" + juce::String (engine->getCurrentPosition(), 4) + "}"); }
        else if (c == "stop") { engine->stop(); juce::Timer::callAfterDelay (3000, [&] { juce::String o ("{\"clips\":["); bool f = true;
                for (auto t : tr) for (auto id : cm.getClipsOnTrack (t)) if (auto* ci = cm.getClip (id); ci != nullptr && ci->isAudio()) { o << (f ? "" : ",") << "[\"" << (ci->audio().primaryEvent() ? magda::sourcePathOf (ci->audio().primaryEvent()->sourceId) : juce::String()) << "\"," << juce::String (ci->placement.startBeat / 2.0, 9) << ",0]"; f = false; }
                say (o + "]}"); }); }
        else if (c == "loop") { engine->setLoopRegionBeats ({ { 0.0 }, { 4.0 } }); engine->setLooping (true); say ("{\"loop\":true}"); }
        else if (c == "churn") { step = 0; churn(); }
        else if (c == "poll") { poller.f = [&] { say ("P " + juce::String (engine->getCurrentPosition(), 6) + " " + juce::String (std::chrono::duration<double> (std::chrono::system_clock::now().time_since_epoch()).count(), 6)); }; poller.startTimer (20); say ("{\"poll\":true}"); }
        else if (c == "quit") juce::MessageManager::getInstance()->stopDispatchLoop(); };
    std::thread rd ([&] { std::string l; while (std::getline (std::cin, l)) { juce::String c (l); juce::MessageManager::callAsync ([&cmd, c] { cmd (c.trim()); }); if (l == "quit") return; } });
    juce::MessageManager::getInstance()->runDispatchLoop(); rd.join(); std::cout.flush(); magda::engine::BlockProfile::report(); std::_Exit (0);
}
