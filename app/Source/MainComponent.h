// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "RigEngine.h"

// A horizontal level meter: -60 dBFS (empty) to 0 dBFS (full).
class LevelMeter final : public juce::Component
{
public:
    explicit LevelMeter (juce::String labelText) : label (std::move (labelText)) {}

    void setPeak (float newPeak, bool channelActive);   // linear peak of the last ~33 ms
    void mouseDown (const juce::MouseEvent&) override;   // click clears the clip light
    void paint (juce::Graphics& g) override;

private:
    juce::String label;
    float displayed = 0.0f;   // linear, with a falling decay
    float heldPeakDb = -100.0f;
    bool clipped = false;
    bool active = false;
};

class MainComponent final : public juce::Component,
                            private juce::Timer
{
public:
    MainComponent();
    ~MainComponent() override;

    void resized() override;
    void paint (juce::Graphics& g) override;

private:
    void timerCallback() override;
    void updateStatus();
    void saveDeviceState();

    static juce::File deviceStateFile();

    RigEngine engine;
    juce::AudioDeviceManager deviceManager;

    juce::AudioDeviceSelectorComponent deviceSelector {
        deviceManager,
        0, RigEngine::kNumInputs,     // min / max input channels
        0, RigEngine::kNumOutputs,    // min / max output channels
        false, false,                 // no MIDI
        false,                        // show channels individually, not as stereo pairs
        false                         // show buffer size / sample rate directly
    };

    LevelMeter meterIn1 { "In 1 (SM57)" };
    LevelMeter meterIn2 { "In 2 (loopback)" };

    juce::ToggleButton toneButton { "Test tone (200 Hz)" };
    juce::Slider toneLevel { juce::Slider::LinearHorizontal, juce::Slider::TextBoxRight };
    juce::ComboBox toneOutput;
    juce::TextButton stopButton { "STOP (Esc)" };

    juce::Label status;
    juce::String deviceError;   // from AudioDeviceManager::initialise, empty if all went well
};