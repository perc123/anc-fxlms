// SPDX-License-Identifier: AGPL-3.0-or-later

#include "MainComponent.h"

#include <cmath>

// ===========================================================================
// LevelMeter
// ===========================================================================

void LevelMeter::setPeak (float newPeak, bool channelActive)
{
    active = channelActive;

    // Fall by about 20 dB per second at a 30 Hz refresh, jump up immediately.
    displayed = std::max (newPeak, displayed * 0.86f);

    const float newPeakDb = juce::Decibels::gainToDecibels (newPeak, -100.0f);
    heldPeakDb = std::max (heldPeakDb - 0.5f, newPeakDb);

    if (newPeakDb > -1.0f)
        clipped = true;   // latched until clicked

    repaint();
}

void LevelMeter::mouseDown (const juce::MouseEvent&)
{
    clipped = false;
    repaint();
}

void LevelMeter::paint (juce::Graphics& g)
{
    auto area = getLocalBounds().toFloat();
    const auto labelArea = area.removeFromLeft (130.0f);
    const auto textArea = area.removeFromRight (110.0f);
    const auto clipArea = area.removeFromRight (24.0f).withSizeKeepingCentre (14.0f, 14.0f);
    const auto bar = area.reduced (2.0f, 6.0f);

    g.setColour (juce::Colours::white);
    g.drawText (label, labelArea, juce::Justification::centredLeft);

    g.setColour (juce::Colours::black);
    g.fillRect (bar);

    const float db = juce::Decibels::gainToDecibels (displayed, -60.0f);
    const float fraction = juce::jmap (db, -60.0f, 0.0f, 0.0f, 1.0f);
    const auto colour = db > -6.0f ? juce::Colours::orange : juce::Colours::limegreen;
    g.setColour (active ? colour : juce::Colours::darkgrey);
    g.fillRect (bar.withWidth (bar.getWidth() * fraction));

    // Mark -18 dBFS, the target peak from Lesson 0.
    const float x18 = bar.getX() + bar.getWidth() * juce::jmap (-18.0f, -60.0f, 0.0f, 0.0f, 1.0f);
    g.setColour (juce::Colours::white.withAlpha (0.6f));
    g.drawVerticalLine (juce::roundToInt (x18), bar.getY(), bar.getBottom());

    g.setColour (clipped ? juce::Colours::red : juce::Colours::darkred.withAlpha (0.3f));
    g.fillEllipse (clipArea);

    g.setColour (juce::Colours::white);
    const auto text = active ? juce::String (heldPeakDb, 1) + " dBFS" : juce::String ("inactive");
    g.drawText (text, textArea, juce::Justification::centredRight);
}

// ===========================================================================
// MainComponent
// ===========================================================================

juce::File MainComponent::deviceStateFile()
{
    return juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
        .getChildFile ("ANC Rig")
        .getChildFile ("audio-device.xml");
}

MainComponent::MainComponent()
{
    // ---- Audio device ------------------------------------------------------
    const auto saved = juce::parseXML (deviceStateFile());
    deviceError = deviceManager.initialise (RigEngine::kNumInputs,
                                            RigEngine::kNumOutputs,
                                            saved.get(),
                                            true,          // fall back to the default device
                                            "*Rubix*");    // preferred device if nothing is saved

    deviceManager.addAudioCallback (&engine);

    // ---- Widgets -------------------------------------------------------------
    addAndMakeVisible (deviceSelector);
    addAndMakeVisible (meterIn1);
    addAndMakeVisible (meterIn2);

    toneLevel.setRange (-60.0, RigEngine::kMaxToneDb, 0.5);
    toneLevel.setTextValueSuffix (" dBFS");
    toneLevel.setValue (-40.0, juce::dontSendNotification);
    engine.setToneLevelDb (-40.0f);
    toneLevel.onValueChange = [this] { engine.setToneLevelDb ((float) toneLevel.getValue()); };
    addAndMakeVisible (toneLevel);

    toneOutput.addItem ("Out 1 (KRK A, noise)", 1);
    toneOutput.addItem ("Out 2 (KRK B, anti-noise)", 2);
    toneOutput.addItem ("Out 3 (loopback)", 3);
    toneOutput.setSelectedId (3, juce::dontSendNotification);   // safest default
    toneOutput.onChange = [this] { engine.setToneOutput (toneOutput.getSelectedId() - 1); };
    addAndMakeVisible (toneOutput);

    toneButton.onClick = [this]
    {
        const bool on = toneButton.getToggleState();
        engine.setToneEnabled (on);
        toneOutput.setEnabled (! on);   // the output can only change while silent
    };
    addAndMakeVisible (toneButton);

    stopButton.setColour (juce::TextButton::buttonColourId, juce::Colours::darkred);
    stopButton.addShortcut (juce::KeyPress (juce::KeyPress::escapeKey));
    stopButton.onClick = [this]
    {
        engine.setToneEnabled (false);
        toneButton.setToggleState (false, juce::dontSendNotification);
        toneOutput.setEnabled (true);
    };
    addAndMakeVisible (stopButton);

    status.setJustificationType (juce::Justification::topLeft);
    status.setFont (juce::FontOptions (juce::Font::getDefaultMonospacedFontName(), 13.0f,
                                       juce::Font::plain));
    addAndMakeVisible (status);

    setSize (720, 760);
    startTimerHz (30);
}

MainComponent::~MainComponent()
{
    stopTimer();
    saveDeviceState();
    deviceManager.removeAudioCallback (&engine);
    deviceManager.closeAudioDevice();
}

void MainComponent::saveDeviceState()
{
    if (auto xml = deviceManager.createStateXml())
    {
        const auto file = deviceStateFile();
        file.getParentDirectory().createDirectory();
        xml->writeTo (file);
    }
}

void MainComponent::timerCallback()
{
    meterIn1.setPeak (engine.takeInputPeak (0), engine.isInputActive (0));
    meterIn2.setPeak (engine.takeInputPeak (1), engine.isInputActive (1));
    updateStatus();
}

void MainComponent::updateStatus()
{
    auto* device = deviceManager.getCurrentAudioDevice();
    if (device == nullptr)
    {
        status.setText ("No audio device open. " + deviceError, juce::dontSendNotification);
        return;
    }

    const double rate = device->getCurrentSampleRate();
    const int buffer = device->getCurrentBufferSizeSamples();

    juce::String text;
    text << "Device:       " << device->getName() << "\n"
         << "Sample rate:  " << juce::String (rate, 0) << " Hz"
         << (std::abs (rate - 48000.0) < 0.5 ? "" : "   <-- WARNING: lessons assume 48000 Hz") << "\n"
         << "Buffer:       " << buffer << " samples (" << juce::String (1000.0 * buffer / rate, 2) << " ms)\n"
         << "Reported latency (in/out): " << device->getInputLatencyInSamples() << " / "
         << device->getOutputLatencyInSamples() << " samples\n"
         << "Active inputs:  " << device->getActiveInputChannels().toString (2) << " (binary, ch 1 = rightmost)\n"
         << "Active outputs: " << device->getActiveOutputChannels().toString (2) << "\n"
         << "CPU load:     " << juce::String (100.0 * deviceManager.getCpuUsage(), 1) << " %\n"
         << "XRuns:        " << deviceManager.getXRunCount();

    status.setText (text, juce::dontSendNotification);
}

void MainComponent::paint (juce::Graphics& g)
{
    g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
}

void MainComponent::resized()
{
    auto area = getLocalBounds().reduced (12);

    deviceSelector.setBounds (area.removeFromTop (300));
    area.removeFromTop (8);

    meterIn1.setBounds (area.removeFromTop (32));
    meterIn2.setBounds (area.removeFromTop (32));
    area.removeFromTop (12);

    auto toneRow = area.removeFromTop (28);
    toneButton.setBounds (toneRow.removeFromLeft (170));
    toneOutput.setBounds (toneRow.removeFromLeft (220));
    toneRow.removeFromLeft (8);
    toneLevel.setBounds (toneRow);
    area.removeFromTop (8);

    stopButton.setBounds (area.removeFromTop (36).removeFromLeft (160));
    area.removeFromTop (12);

    status.setBounds (area);
}