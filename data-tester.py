import numpy as np
import matplotlib.pyplot as plt
import os

def explore_and_plot_seeg(file_name, num_channels=3, time_window_seconds=10, sfreq=1000):
    """
    Loads a specific chunk of an sEEG .npz file and plots a few channels 
    to avoid overloading the RAM.
    
    Parameters:
    - file_name: The path or name of the .npz file.
    - num_channels: How many sEEG channels to plot.
    - time_window_seconds: How many seconds of signal to visualize.
    - sfreq: Sampling frequency in Hz (standard is usually 500, 1000, or 2000).
    """
    
    # Check if the file exists
    if not os.path.exists(file_name):
        print(f"Error: The file {file_name} was not found.")
        return

    print(f"Opening file: {file_name} (Lazy loading...)")
    
    # 1. Open the file in lazy mode (does not load data into RAM yet)
    data = np.load(file_name)
    
    # 2. Print available arrays inside the .npz archive
    print("\n--- File Contents ---")
    print(f"Arrays found inside the file: {data.files}")
    
    # Assume the first key contains our main signal matrix
    # Change 'signal_key' if the actual data is stored under a different name
    signal_key = data.files[0] 
    
    print(f"\nExtracting chunk from array: '{signal_key}'...")
    
    # 3. Load only a small chunk of the data into RAM
    # We calculate how many samples to extract based on the sampling frequency
    samples_to_extract = time_window_seconds * sfreq
    
    # Assuming data shape is (channels, time) or (time, channels)
    # We load a small slice. We use a try-except block to handle shape variations
    try:
        # Load a slice: all channels (or up to num_channels), limited time samples
        # Note: loading a slice from an .npz might still load the whole array into RAM 
        # depending on how it was saved. If it crashes, we might need memory mapping.
        signal_chunk = data[signal_key][:num_channels, :samples_to_extract]
        
        # If the shape is reversed (time, channels), transpose it
        if signal_chunk.shape[0] > signal_chunk.shape[1]:
            signal_chunk = data[signal_key][:samples_to_extract, :num_channels].T
            
    except Exception as e:
        print(f"Error while extracting data chunk: {e}")
        return

    print(f"Successfully loaded chunk of shape: {signal_chunk.shape} (Channels, Samples)")

    # 4. Plot the extracted signal
    print("\nPlotting data...")
    time_axis = np.linspace(0, time_window_seconds, signal_chunk.shape[1])
    
    plt.figure(figsize=(12, 6))
    
    for i in range(signal_chunk.shape[0]):
        # Add a vertical offset to separate channels visually
        offset = i * (np.max(np.abs(signal_chunk)) * 1.5)
        plt.plot(time_axis, signal_chunk[i] + offset, label=f"Channel {i+1}")

    plt.title(f"sEEG Signal Preview - {file_name}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude (Channels with offset)")
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# --- EXECUTION ---
# Replace 'DQ0040WG.npz' with the actual path to one of your files
file_to_test = 'CN data/' + 'DB470450_WHOLE_monopolar.npz' 

explore_and_plot_seeg(file_to_test, num_channels=3, time_window_seconds=10, sfreq=1000)