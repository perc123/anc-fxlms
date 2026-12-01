#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

// Temporary placeholder: proves that JUCE builds and a window opens.
class MainComponent final : public juce::Component
{
public:
    MainComponent() { setSize (720, 760); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
        g.setColour (juce::Colours::white);
        g.setFont (juce::FontOptions (24.0f));
        g.drawText ("ANC Rig: build OK", getLocalBounds(), juce::Justification::centred);
    }
};