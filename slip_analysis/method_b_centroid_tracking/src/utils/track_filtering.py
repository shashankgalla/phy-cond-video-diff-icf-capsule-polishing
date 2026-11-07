"""
Utilities for track processing and filtering.
"""

from typing import List, Dict
import numpy as np


def find_consecutive_segments(frame_numbers: List[int]) -> List[List[int]]:
    """
    Find consecutive frame segments in a list of frame numbers.
    
    Args:
        frame_numbers: List of frame numbers (must be sorted)
        
    Returns:
        List of consecutive frame segments
    """
    if not frame_numbers:
        return []
    
    segments = []
    current_segment = [frame_numbers[0]]
    
    for i in range(1, len(frame_numbers)):
        if frame_numbers[i] == frame_numbers[i-1] + 1:
            # Consecutive frame
            current_segment.append(frame_numbers[i])
        else:
            # Break in sequence - save current segment and start new one
            segments.append(current_segment)
            current_segment = [frame_numbers[i]]
    
    # Add the last segment
    segments.append(current_segment)
    
    return segments


def filter_longest_consecutive_segment(track_frames: List[Dict]) -> List[Dict]:
    """
    Filter track to keep only the longest consecutive segment.
    
    This is critical for accurate velocity calculation as non-consecutive
    frames will create artificial velocity spikes.
    
    Args:
        track_frames: List of track frame dictionaries with 'frame' key
        
    Returns:
        Filtered list containing only the longest consecutive segment
    """
    if not track_frames:
        return []
    
    # Sort frames by frame number
    sorted_frames = sorted(track_frames, key=lambda x: x['frame'])
    frame_numbers = [f['frame'] for f in sorted_frames]
    
    # Find all consecutive segments
    segments = find_consecutive_segments(frame_numbers)
    
    # Keep only the longest consecutive segment
    longest_segment = max(segments, key=len)
    
    # Filter track data to only include frames in longest segment
    consecutive_frames = []
    for frame_data in sorted_frames:
        if frame_data['frame'] in longest_segment:
            consecutive_frames.append(frame_data)
    
    return consecutive_frames


def filter_tracks_by_length(track_data: Dict[int, List[Dict]], 
                            min_length: int = 10,
                            filter_consecutive: bool = True) -> Dict[int, List[Dict]]:
    """
    Filter tracks to keep only those with sufficient consecutive frames.
    
    Args:
        track_data: Dictionary mapping track_id to list of frame data
        min_length: Minimum number of consecutive frames required
        filter_consecutive: If True, filter to longest consecutive segment first
        
    Returns:
        Filtered track data dictionary
    """
    filtered_tracks = {}
    
    for track_id, track_frames in track_data.items():
        if filter_consecutive:
            # Filter to longest consecutive segment
            consecutive_frames = filter_longest_consecutive_segment(track_frames)
        else:
            consecutive_frames = sorted(track_frames, key=lambda x: x['frame'])
        
        # Keep track if it meets minimum length requirement
        if len(consecutive_frames) >= min_length:
            filtered_tracks[track_id] = consecutive_frames
    
    return filtered_tracks


def analyze_track_segments(track_data: Dict[int, List[Dict]]) -> Dict:
    """
    Analyze consecutive segments in track data.
    
    Args:
        track_data: Dictionary mapping track_id to list of frame data
        
    Returns:
        Statistics about track segments
    """
    stats = {
        'total_tracks': len(track_data),
        'tracks_with_gaps': 0,
        'consecutive_lengths': [],
        'gap_counts': [],
        'max_gap_sizes': []
    }
    
    for track_id, track_frames in track_data.items():
        sorted_frames = sorted(track_frames, key=lambda x: x['frame'])
        frame_numbers = [f['frame'] for f in sorted_frames]
        
        # Find all segments
        segments = find_consecutive_segments(frame_numbers)
        
        # Analyze
        if len(segments) > 1:
            stats['tracks_with_gaps'] += 1
            stats['gap_counts'].append(len(segments) - 1)
            
            # Calculate gap sizes
            gaps = []
            for i in range(len(segments) - 1):
                gap_size = segments[i+1][0] - segments[i][-1] - 1
                gaps.append(gap_size)
            stats['max_gap_sizes'].append(max(gaps) if gaps else 0)
        else:
            stats['gap_counts'].append(0)
            stats['max_gap_sizes'].append(0)
        
        # Store longest consecutive length
        longest_length = max(len(seg) for seg in segments)
        stats['consecutive_lengths'].append(longest_length)
    
    # Compute summary statistics
    if stats['consecutive_lengths']:
        stats['min_consecutive_length'] = min(stats['consecutive_lengths'])
        stats['max_consecutive_length'] = max(stats['consecutive_lengths'])
        stats['mean_consecutive_length'] = np.mean(stats['consecutive_lengths'])
        stats['tracks_with_10plus_frames'] = sum(1 for l in stats['consecutive_lengths'] if l >= 10)
        stats['tracks_with_20plus_frames'] = sum(1 for l in stats['consecutive_lengths'] if l >= 20)
    
    return stats

