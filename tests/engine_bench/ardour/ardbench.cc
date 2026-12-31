// Bake-off runner for Ardour (libardour, no GUI). Same command line and stdin protocol as tebench, plus the period.
#include <iostream>
#include <thread>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <glibmm.h>
#include "pbd/debug.h"
#include "pbd/event_loop.h"
#include "ardour/audioengine.h"
#include "ardour/audio_track.h"
#include "ardour/audioregion.h"
#include "ardour/audiofilesource.h"
#include "ardour/lua_api.h"
#include "ardour/playlist.h"
#include "ardour/plugin_manager.h"
#include "ardour/rc_configuration.h"
#include "ardour/region_factory.h"
#include "ardour/source_factory.h"
#include "ardour/session.h"
#include "ardour/session_directory.h"
#include "ardour/port_set.h"
#include "ardour/io.h"
#include "ardour/monitor_control.h"
#include "ardour/record_enable_control.h"
#include "ardour/plugin_insert.h"
#include "ardour/location.h"
#include "ardour/meter.h"
#include "ardour/gain_control.h"
#include "common.h"
using namespace std; using namespace ARDOUR; using namespace SessionUtils; using namespace PBD;
static atomic<int> xr;
int main (int argc, char** argv) {
	string mode = argv[1], dir = argv[2], pd = argv[6], dev = argv[7]; int nt = atoi (argv[3]), np = atoi (argv[4]), lat = atoi (argv[5]), nin = atoi (argv[8]), thr = atoi (argv[9]);
	g_setenv ("VST3_PATH", pd.c_str (), 1);
	SessionUtils::init (true);
	Config->set_processor_usage (thr > 0 ? thr : 0);       // 0 = all cores
	Config->set_use_master_volume (false); Config->set_auto_connect_standard_busses (false); Config->set_output_auto_connect (AutoConnectMaster); Config->set_input_auto_connect (ManualConnect);
	AudioEngine* e = AudioEngine::create ();
	if (!e->set_backend ("JACK/Pipewire", "ardbench", "")) { cout << "{\"error\":\"backend\",\"ready\":false}" << endl; return 1; }
	if (e->start () != 0) { cout << "{\"error\":\"start\",\"ready\":false}" << endl; return 1; }
	string sd = "/tmp/ardsess"; if (system (("rm -rf " + sd).c_str ())) {}
	auto t0 = g_get_monotonic_time ();
	BusProfile bp; bp.master_out_channels = 2;
	Session* s = new Session (*e, sd, "s", &bp); e->set_session (s);
	ScopedConnectionList con; s->Xrun.connect_same_thread (con, [](samplepos_t) { ++xr; });
	auto tr = s->new_audio_track (mode == "play" ? 2 : 1, 2, std::shared_ptr<RouteGroup> (), nt, "T", PresentationInfo::max_order, Normal, false);
	int i = 0;
	if (mode == "play") for (auto& t : tr) {
		char b[32]; snprintf (b, 32, "/t%02d.wav", i++); SourceList sl;
		for (int c = 0; c < 2; ++c) sl.push_back (SourceFactory::createExternal (DataType::AUDIO, *s, dir + b, c, Source::Flag (0), true, true));
		PropertyList pl; pl.add (Properties::start, timepos_t (0)); pl.add (Properties::length, sl[0]->length ()); pl.add (Properties::name, string (b)); pl.add (Properties::whole_file, false);
		auto r = RegionFactory::create (sl, pl); auto ar = dynamic_pointer_cast<AudioRegion> (r); ar->set_fade_in_active (false); ar->set_fade_out_active (false);
		t->playlist ()->add_region (r, timepos_t (0));
	} else for (auto& t : tr) {
		t->input ()->nth (0)->connect (dev + ":out_" + to_string (++i));
		if (mode == "mon") t->monitoring_control ()->set_value (MonitorInput, Controllable::NoGroup);
		t->rec_enable_control ()->set_value (1, Controllable::NoGroup);
	}
	for (auto& t : tr) for (int c = 0; c < 2; ++c) if (!t->output ()->nth (c)->connected ()) t->output ()->nth (c)->connect (s->master_out ()->input ()->nth (c)->name ());
	{ auto t = tr.front (); cerr << "T0 out connected " << t->output ()->nth (0)->connected () << " regions " << t->playlist ()->n_regions () << " len " << (t->playlist ()->n_regions () ? t->playlist ()->region_list_property ().rlist ().front ()->length_samples () : 0) << endl; }
	int ok = 0; vector<std::shared_ptr<AudioTrack>> tv (tr.begin (), tr.end ());
	if (np > 0 || mode == "play") { auto& pm = PluginManager::instance (); Config->set_plugin_path_vst3 (pd); pm.refresh (false);
		for (auto const& p : pm.vst3_plugin_info ()) cerr << "vst3 " << p->name << " " << p->unique_id << endl;
		for (i = 0; i < np; ++i) { auto p = LuaAPI::new_plugin (s, (lat > 0 && i % lat == 0) ? "TTLate" : "TTLoad", ARDOUR::VST3, ""); if (p && tv[i % nt]->add_processor (p, PreFader) == 0) { p->activate (); ++ok; } } }
	auto m = s->master_out ()->output (); m->nth (0)->connect (dev + ":in_1"); m->nth (1)->connect (dev + ":in_2");
	double ms = (g_get_monotonic_time () - t0) / 1000.0; Glib::usleep (2500000);
	printf ("{\"ready\":true,\"load_ms\":%.0f,\"plugins_live\":%d,\"block\":%d,\"graph_latency\":%ld}\n", ms, ok, (int) s->get_block_size (), (long) s->worst_route_latency ()); fflush (stdout);
	string c; bool looping = false;
	while (getline (cin, c)) {
		if (c == "play") { s->reset_xrun_count (); if (looping) s->request_play_loop (true); else s->request_locate (0, false, MustRoll); puts ("{\"playing\":true}"); }
		else if (c == "rec") { s->reset_xrun_count (); s->maybe_enable_record (); s->request_roll (); puts ("{\"recording\":true}"); }
		else if (c == "stat") cerr << "gain " << tv[0]->gain_control ()->get_value () << " meter0 " << tv[0]->peak_meter ()->meter_level (0, MeterPeak) << " master " << s->master_out ()->peak_meter ()->meter_level (0, MeterPeak) << " mon " << tv[0]->monitoring_state () << endl, printf ("{\"xruns\":%d,\"cpu\":%.4f,\"pos\":%.4f}\n", s->get_xrun_count (), e->get_dsp_load () / 100, s->transport_sample () / 48000.0);
		else if (c == "stop") { s->request_stop (); Glib::usleep (3000000); string o = "{\"clips\":["; bool f = true;
			for (auto& t : tv) t->playlist ()->foreach_region ([&](std::shared_ptr<Region> r) { auto fs = dynamic_pointer_cast<FileSource> (r->source (0)); char b[600]; snprintf (b, 600, "%s[\"%s\",%.9f,%.9f]", f ? "" : ",", fs ? fs->path ().c_str () : "?", r->position_sample () / 48000.0, r->start_sample () / 48000.0); o += b; f = false; });
			puts ((o + "]}").c_str ()); }
		else if (c == "loop") { auto* l = new Location (*s, timepos_t (0), timepos_t ((samplepos_t) 96000), "Loop", Location::IsAutoLoop); s->locations ()->add (l, true); s->set_auto_loop_location (l); looping = true; if (getenv ("NOFADE")) Config->set_loop_fade_choice (NoLoopFade); puts ("{\"loop\":true}"); }
		else if (c == "churn") { std::shared_ptr<Processor> cp; AudioTrackList ct;
			const int N = getenv ("CHURN") ? atoi (getenv ("CHURN")) : 40; for (int k = 0; k < N; ++k) { auto& t = tv[((k + 1) * 7) % tv.size ()];
				static std::shared_ptr<AudioTrack> on;
				switch (k % 4) { case 0: cp = LuaAPI::new_plugin (s, "TTLoad", ARDOUR::VST3, ""); on = t; if (cp) { t->add_processor (cp, PreFader); cp->activate (); } else puts ("ERR plug"); break;
					case 1: ct = s->new_audio_track (2, 2, std::shared_ptr<RouteGroup> (), 1, "X", PresentationInfo::max_order, Normal, false); break;
					case 2: if (cp) on->remove_processor (cp); cp.reset (); break;
					case 3: if (!ct.empty ()) s->remove_route (ct.front ()); ct.clear (); break; }
				Glib::usleep (N > 40 ? 100000 : 200000); }
			puts ("{\"churned\":40}"); }
		else if (c == "poll") { std::thread ([s] { for (;;) { char b[99]; snprintf (b, 99, "P %.6f %.6f\n", s->audible_sample () / 48000.0, g_get_real_time () / 1e6); fputs (b, stdout); fflush (stdout); Glib::usleep (20000); } }).detach (); puts ("{\"poll\":true}"); }
		else if (c == "quit") break;
		fflush (stdout);
	}
	fflush (stdout); e->remove_session (); delete s; e->stop (); _exit (0);
}
