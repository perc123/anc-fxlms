// SPDX-License-Identifier: AGPL-3.0-or-later

#include "RigEngine.h"

#include <algorithm>
#include <cmath>

namespace
{
// For a physical channel number, return its position among the active
// channels (the packed index the callback uses), or -1 if it is not active.
int packedIndex (const juce::BigInteger& active, int physicalChannel)
{
    if (! active[physicalChannel])
        return -1;

    int slot = 0;
    for (int ch = 0; ch < physicalChannel; ++ch)
        if (active[ch])
            ++slot;
    return slot;
}

void raiseToAtLeast (std::atomic<float>& target, float value) noexcept
{
    float previous = target.load (std::memory_order_relaxed);
    while (value > previous
           && ! target.compare_exchange_weak (previous, value, std::memory_order_relaxed))
    {
        // compare_exchange_weak reloaded `previous`; try again.
    }
}
} // namespace

// ---- GUI thread -----------------------------------------------------------

void RigEngine::setToneEnabled (bool enabled) noexcept
{
    toneEnabled.store (enabled);
}

void RigEngine::setToneLevelDb (float levelDb) noexcept
{
    const float clamped = std::clamp (levelDb, -60.0f, kMaxToneDb);
    toneGainTarget.store (juce::Decibels::decibelsToGain (clamped));
}

void RigEngine::setToneOutput (int physicalOutput) noexcept
{
    if (toneEnabled.load())
        return;   // never move a sounding tone to another speaker

    if (physicalOutput >= 0 && physicalOutput < kNumOutputs)
        toneOutput.store (physicalOutput);
}

float RigEngine::takeInputPeak (int physicalInput) noexcept
{
    if (physicalInput < 0 || physicalInput >= kNumInputs)
        return 0.0f;
    return inputPeak[(size_t) physicalInput].exchange (0.0f, std::memory_order_relaxed);
}

bool RigEngine::isInputActive (int physicalInput) const noexcept
{
    if (physicalInput < 0 || physicalInput >= kNumInputs)
        return false;
    return inputSlot[(size_t) physicalInput].load() >= 0;
}

// ---- Audio thread ---------------------------------------------------------

void RigEngine::audioDeviceAboutToStart (juce::AudioIODevice* device)
{
    sampleRate = device->getCurrentSampleRate();
    phase = 0.0;
    phaseIncrement = juce::MathConstants<double>::twoPi * kToneHz / sampleRate;

    toneGain.reset (sampleRate, 0.02);        // 20 ms ramp: no clicks
    toneGain.setCurrentAndTargetValue (0.0f);

    const auto activeIn = device->getActiveInputChannels();
    const auto activeOut = device->getActiveOutputChannels();
    for (int ch = 0; ch < kNumInputs; ++ch)
        inputSlot[(size_t) ch].store (packedIndex (activeIn, ch));
    for (int ch = 0; ch < kNumOutputs; ++ch)
        outputSlot[(size_t) ch].store (packedIndex (activeOut, ch));
}

void RigEngine::audioDeviceStopped()
{
    for (auto& slot : inputSlot)
        slot.store (-1);
    for (auto& slot : outputSlot)
        slot.store (-1);
}

void RigEngine::audioDeviceIOCallbackWithContext (const float* const* inputChannelData,
                                                  int numInputChannels,
                                                  float* const* outputChannelData,
                                                  int numOutputChannels,
                                                  int numSamples,
                                                  const juce::AudioIODeviceCallbackContext&)
{
    // 1. Meters: block peak of each physical input we care about.
    for (int ch = 0; ch < kNumInputs; ++ch)
    {
        const int slot = inputSlot[(size_t) ch].load (std::memory_order_relaxed);
        if (slot < 0 || slot >= numInputChannels || inputChannelData[slot] == nullptr)
            continue;

        float peak = 0.0f;
        const float* in = inputChannelData[slot];
        for (int n = 0; n < numSamples; ++n)
            peak = std::max (peak, std::abs (in[n]));
        raiseToAtLeast (inputPeak[(size_t) ch], peak);
    }

    // 2. Outputs start as silence: the device gives us undefined memory.
    for (int i = 0; i < numOutputChannels; ++i)
        if (outputChannelData[i] != nullptr)
            std::fill_n (outputChannelData[i], numSamples, 0.0f);

    // 3. Test tone on one output, with a ramped gain.
    toneGain.setTargetValue (toneEnabled.load (std::memory_order_relaxed)
                                 ? toneGainTarget.load (std::memory_order_relaxed)
                                 : 0.0f);

    const int outCh = toneOutput.load (std::memory_order_relaxed);
    const int slot = outputSlot[(size_t) outCh].load (std::memory_order_relaxed);
    float* out = (slot >= 0 && slot < numOutputChannels) ? outputChannelData[slot] : nullptr;

    if (out == nullptr || (! toneGain.isSmoothing() && toneGain.getCurrentValue() <= 0.0f))
        return;   // nothing to play (also keeps the phase still while silent)

    for (int n = 0; n < numSamples; ++n)
    {
        out[n] = toneGain.getNextValue() * static_cast<float> (std::sin (phase));
        phase += phaseIncrement;
        if (phase >= juce::MathConstants<double>::twoPi)
            phase -= juce::MathConstants<double>::twoPi;
    }
}