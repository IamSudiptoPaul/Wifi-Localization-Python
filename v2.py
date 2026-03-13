import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import math

def plot_cosine_similarity(similarity_matrix, classes, title='Cosine Similarity'):
    """ Plot the cosine similarity matrix.
    """
    plt.figure(figsize=(10, 8))
    plt.imshow(similarity_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)

    plt.tight_layout()
    plt.show()

def plot_wifi_hotspot_signal_strengths(features, labels, label_names):
    """ Histogram of the wifi access point signal strength.
    """
    subplots_per_row = 3
    num_plots = len(labels)
    rows = int(math.ceil(num_plots / subplots_per_row))

    fig, axarr = plt.subplots(rows, subplots_per_row, figsize=(15, rows * 4), squeeze=False)

    for i in range(num_plots):
        row = i // subplots_per_row
        col = i % subplots_per_row
        
        # Plotting the signal strengths
        axarr[row, col].bar(range(len(label_names)), features[i, :])
        axarr[row, col].set_title(labels[i], fontsize=10)
        
        # FIX: Set fixed ticks before setting ticklabels to avoid UserWarning
        axarr[row, col].set_xticks(range(len(label_names)))
        axarr[row, col].set_xticklabels(label_names, rotation='vertical', fontsize=8)
        axarr[row, col].set_ylabel('dBm')

    # Remove empty subplots if any
    for j in range(i + 1, rows * subplots_per_row):
        fig.delaxes(axarr[j // subplots_per_row, j % subplots_per_row])

    plt.tight_layout()
    plt.show()

def extract_wifi_location_features(fileName):
    """ Extract features, labels, and mac addresses from the text file.
    """
    mac_addresses = dict()

    # First pass: Identify all unique MAC addresses to define feature vector size
    with open(fileName, 'r') as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith('~^~'):
                mac_addr = line.split('~~')[0]
                if mac_addr not in mac_addresses:
                    mac_addresses[mac_addr] = len(mac_addresses)

    # Second pass: Extract data
    labels = []
    features = []
    current_features = None

    with open(fileName, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            if line.startswith('~^~'):
                # New location label found
                labels.append(line[3:-4])
                
                if current_features is not None:
                    features.append(current_features)
                
                current_features = np.full(len(mac_addresses), np.nan)
            else:
                # Signal strength data
                parts = line.split('~~')
                mac_addr = parts[0]
                strength = float(parts[-1])
                if mac_addr in mac_addresses:
                    current_features[mac_addresses[mac_addr]] = strength

        # Append the very last set of features
        if current_features is not None:
            features.append(current_features)

    return np.array(features), labels, list(mac_addresses.keys())

# ... (Keep the previous functions: plot_cosine_similarity, plot_wifi_hotspot_signal_strengths, extract_wifi_location_features)

if __name__ == "__main__":
    # FILE PATHS
    file_p1 = "/Users/sudiptogoldfish/code files/7040B UC Lab/WEEK 7 A4/SudiptoPaul.txt"
    # Assuming Person_2 exists for TO DO 4
    file_p2 = "/Users/sudiptogoldfish/code files/7040B UC Lab/WEEK 7 A4/A4_Reserve_Data_2022/Person_2.txt" 

    # --- TO DO 1: Signal Data ---
    features, labels, label_names = extract_wifi_location_features(file_p1)
    features[np.isnan(features)] = -100
    
    # Exporting/Saving Fig 1
    plot_wifi_hotspot_signal_strengths(features, labels, label_names)
    plt.savefig("Fig_1_Signal_Data.png") 
    print("Fig 1 saved.")

    # --- TO DO 2: Similarity Matrix Calculation ---
    similarity_matrix = cosine_similarity(features)

    # --- TO DO 3: Plot and Save Fig 2 ---
    plot_cosine_similarity(similarity_matrix, labels, title='Fig 2 Similarity Data Self')
    plt.savefig("Fig_2_Similarity_Data_Self.png")
    print("Fig 2 saved.")

    # --- TO DO 4: Combined Data ---
    # Load second person's data (using the same extraction logic)
    features2, labels2, _ = extract_wifi_location_features(file_p2)
    features2[np.isnan(features2)] = -100
    
    # Combine features and labels
    combined_features = np.vstack((features, features2))
    combined_labels = labels + [l + "_P2" for l in labels2]
    
    combined_similarity = cosine_similarity(combined_features)
    plot_cosine_similarity(combined_similarity, combined_labels, title='Fig 3 Similarity Data Combined')
    plt.savefig("Fig_3_Similarity_Data_Combined.png")
    print("Fig 3 saved.")


    '''
    Analysis & Observations

TO DO 1: Observations on Signal Data (Fig. 1)

Unique Fingerprints: You should observe that each location has a distinct "signature" of signal strengths across the available MAC addresses.

Distance Decay: Locations closer to a specific Access Point (AP) show higher dBm values (closer to 0), while distant ones are near -100 dBm.

Environment Interaction: Some locations might show similar patterns if they are in the same room, but different "peaks" if one is blocked by a wall.

TO DO 3: Observations on Self-Similarity (Fig. 2)

Diagonal Dominance: You will notice a strong diagonal line of 1.0 values. This is because every location is 100% identical to itself.

Clustering: If you took multiple scans in the same area, you'll see "blocks" of high similarity.

Low Cross-Similarity: Distinct rooms should show very low similarity (light blue or white), indicating the WiFi environment is different enough to distinguish locations.

TO DO 4: Observations on Combined Data (Fig. 3)

Cross-Person Consistency: When you combine Person 1 and Person 2’s data, you are looking for high similarity between the same locations measured by different people.

Device/Handling Variance: If Person 1 held the phone differently or moved slightly, the similarity for the "same" room might not be a perfect 1.0, but it should still be significantly higher than the similarity between different rooms.

Robustness: If the "Kitchen_P1" and "Kitchen_P2" show high similarity, it proves that WiFi localization is reliable across different users/devices.
    '''