// Test plug-in, the same binary for every engine. Costs real CPU, but the sound comes out unchanged:
// 16 peaking filters per channel at 0 dB (numerator == denominator), then TT_LAT samples of reported delay.
#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>
struct Plug : juce::AudioProcessor {
    static constexpr int N = 16;
    struct S { double x1{}, x2{}, y1{}, y2{}; };
    S st[2][N]; double b0[N], b1[N], b2[N], a1[N], a2[N];
    std::vector<float> dl[2]; int pos = 0;
    Plug() : AudioProcessor (BusesProperties().withInput ("in", juce::AudioChannelSet::stereo()).withOutput ("out", juce::AudioChannelSet::stereo())) { setLatencySamples (TT_LAT); }
    const juce::String getName() const override { return JucePlugin_Name; }
    void prepareToPlay (double sr, int) override {
        for (int i = 0; i < N; ++i) {
            double w = juce::MathConstants<double>::twoPi * (60.0 * std::pow (1.4, i)) / sr, al = std::sin (w) / 2.0;
            b0[i] = 1; b1[i] = -2 * std::cos (w) / (1 + al); b2[i] = (1 - al) / (1 + al); a1[i] = b1[i]; a2[i] = b2[i];
            st[0][i] = st[1][i] = {};
        }
        for (auto& d : dl) d.assign (juce::jmax (1, TT_LAT), 0.0f);
        pos = 0; setLatencySamples (TT_LAT);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& l) const override { auto o = l.getMainOutputChannelSet(); return o == l.getMainInputChannelSet() && (o == juce::AudioChannelSet::stereo() || o == juce::AudioChannelSet::mono()); }
    void processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals nd;
        const int n = b.getNumSamples(), C = juce::jmin (2, b.getNumChannels());
        int p = pos;
        for (int c = 0; c < C; ++c) {
            float* d = b.getWritePointer (c); p = pos;
            for (int s = 0; s < n; ++s) {
                double x = d[s];
                for (int i = 0; i < N; ++i) { auto& z = st[c][i]; double y = b0[i]*x + b1[i]*z.x1 + b2[i]*z.x2 - a1[i]*z.y1 - a2[i]*z.y2; z.x2 = z.x1; z.x1 = x; z.y2 = z.y1; z.y1 = y; x = y; }
               #if TT_LAT > 0
                float o = dl[c][(size_t) p]; dl[c][(size_t) p] = (float) x; if (++p == TT_LAT) p = 0; d[s] = o;
               #else
                d[s] = (float) x;
               #endif
            }
        }
        pos = p;
    }
    double getTailLengthSeconds() const override { return 0; }
    bool acceptsMidi() const override { return false; } bool producesMidi() const override { return false; }
    juce::AudioProcessorEditor* createEditor() override { return nullptr; } bool hasEditor() const override { return false; }
    int getNumPrograms() override { return 1; } int getCurrentProgram() override { return 0; } void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return "d"; } void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override {} void setStateInformation (const void*, int) override {}
};
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Plug(); }
