// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include <juce_audio_devices/juce_audio_devices.h>

#include <array>
#include <atomic>

// Real-time side of the rig app. The audio device calls into this class on the
// audio thread; the GUI talks to it only through the atomics below.
class RigEngine final : public juce::AudioIODeviceCallback
{
public:
    static constexpr int kNumInputs = 2;    // in 1: SM57 (error mic), in 2: loopback
    static constexpr int kNumOutputs = 3;   // out 1: KRK A, out 2: KRK B, out 3: loopback

    // ---- Called from the GUI (message) thread ------------------------------
    void setToneEnabled (bool enabled) noexcept;
    void setToneLevelDb (float levelDb) noexcept;    // clamped to [-60, kMaxToneDb]
    void setToneOutput (int physicalOutput) noexcept; // 0, 1 or 2; only while the tone is off
    bool isToneEnabled() const noexcept { return toneEnabled.load(); }

    // Highest absolute sample value seen on a physical input since the last call.
    // Reading resets it, so the GUI sees every peak exactly once.
    float takeInputPeak (int physicalInput) noexcept;
    bool isInputActive (int physicalInput) const noexcept;

    static constexpr float kMaxToneDb = -12.0f;

    // ---- juce::AudioIODeviceCallback (audio thread) -----------------------
    void audioDeviceAboutToStart (juce::AudioIODevice* device) override;
    void audioDeviceStopped() override;
    void audioDeviceIOCallbackWithContext (const float* const* inputChannelData,
                                           int numInputChannels,
                                           float* const* outputChannelData,
                                           int numOutputChannels,
                                           int numSamples,
                                           const juce::AudioIODeviceCallbackContext& context) override;

private:
    // Physical channel -> index into the packed buffer arrays, or -1 if inactive.
    std::array<std::atomic<int>, kNumInputs> inputSlot { -1, -1 };
    std::array<std::atomic<int>, kNumOutputs> outputSlot { -1, -1, -1 };

    std::array<std::atomic<float>, kNumInputs> inputPeak { 0.0f, 0.0f };

    std::atomic<bool> toneEnabled { false };
    std::atomic<float> toneGainTarget { 0.0f };
    std::atomic<int> toneOutput { 2 };   // default: out 3 (loopback), the safe choice

    // Audio-thread-only state.
    double sampleRate = 48000.0;
    double phase = 0.0;
    double phaseIncrement = 0.0;
    juce::SmoothedValue<float> toneGain;

    static constexpr double kToneHz = 200.0;

    static_assert (std::atomic<float>::is_always_lock_free, "atomic<float> must be lock-free");
};