#!/usr/bin/env python3
"""
Test Audio Generator for Emotion Recognition Demo
Creates simple synthetic audio for testing when no real audio samples are available
"""

import numpy as np
import soundfile as sf
import os

def generate_sine_wave(frequency, duration, sample_rate=22050, amplitude=0.3):
    """Generate a simple sine wave"""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = amplitude * np.sin(2 * np.pi * frequency * t)
    return wave

def generate_test_audio():
    """Generate test audio files for each emotion"""
    
    # Create test_samples directory
    os.makedirs("test_samples", exist_ok=True)
    
    # Different frequency patterns for different "emotions"
    test_configs = [
        ("neutral", 440, 2.5, "Simple tone - neutral baseline"),
        ("happy", 600, 2.5, "Higher pitched - simulating happy"),
        ("sad", 200, 2.5, "Lower pitched - simulating sad"),
        ("angry", 800, 2.5, "High frequency - simulating angry"),
        ("fearful", 350, 2.5, "Mid frequency with modulation"),
        ("surprised", 500, 2.5, "Quick bursts - simulating surprise")
    ]
    
    print("🎵 Generating test audio samples...")
    
    for emotion, freq, duration, description in test_configs:
        filename = f"test_samples/{emotion}_test.wav"
        
        if emotion == "fearful":
            # Add frequency modulation for fearful
            t = np.linspace(0, duration, int(22050 * duration), False)
            modulated_freq = freq + 50 * np.sin(2 * np.pi * 3 * t)  # 3Hz modulation
            wave = 0.3 * np.sin(2 * np.pi * modulated_freq * t)
        elif emotion == "surprised":
            # Create burst pattern for surprised
            wave = np.zeros(int(22050 * duration))
            burst_duration = 0.2
            burst_samples = int(22050 * burst_duration)
            for i in range(0, len(wave), burst_samples * 2):
                end = min(i + burst_samples, len(wave))
                wave[i:end] = generate_sine_wave(freq, burst_duration, 22050)[:end-i]
        else:
            wave = generate_sine_wave(freq, duration)
        
        # Add some noise for realism
        noise = np.random.normal(0, 0.02, len(wave))
        wave_with_noise = wave + noise
        
        # Save as WAV file
        sf.write(filename, wave_with_noise, 22050)
        print(f"✅ Generated: {filename} - {description}")
    
    print(f"\n📁 Test files saved to: test_samples/")
    print("🎯 You can now test the demo with these synthetic audio files!")
    print("\nUsage examples:")
    print("  CLI: python cli_demo.py test_samples/happy_test.wav")
    print("  Web: Upload any file from test_samples/ folder in the Streamlit app")
    
    return True

def main():
    print("🎤 Test Audio Generator for Emotion Recognition")
    print("=" * 50)
    
    try:
        generate_test_audio()
        print("\n✅ Test audio generation complete!")
        
        # Ask if user wants to test immediately
        test_now = input("\n🚀 Test the CLI demo now? (y/n): ").lower().strip()
        if test_now in ['y', 'yes']:
            import subprocess
            try:
                subprocess.run([
                    "python", "cli_demo.py", 
                    "test_samples/happy_test.wav", 
                    "--verbose"
                ])
            except Exception as e:
                print(f"❌ Error running demo: {e}")
                print("You can run it manually: python cli_demo.py test_samples/happy_test.wav")
        
    except Exception as e:
        print(f"❌ Error generating test audio: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())