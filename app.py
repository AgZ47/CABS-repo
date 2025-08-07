import base64
import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, request
from flask_socketio import SocketIO, emit
from ultralytics import YOLO
from collections import deque
import math
from datetime import datetime

app = Flask(__name__)
socketio = SocketIO(app, 
    cors_allowed_origins="*",
    async_mode='threading',
    ping_timeout=60,
    ping_interval=25,
    reconnection=True,
    reconnection_attempts=5,
    reconnection_delay=1000,
    reconnection_delay_max=5000,
    logger=False,
    engineio_logger=False,
    allow_upgrades=True,
    max_http_buffer_size=1e8,
    transports=['websocket', 'polling']
)

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Load multiple YOLO models
models = {
    'default': YOLO(r'boundary.pt'),
    'waste': YOLO(r'trash.pt'),
    'drowning': YOLO(r'drowning_pose.pt')
}

# Set confidence threshold for all models
for model_name, model in models.items():
    model.conf = 0.25  # Revert back to original confidence threshold
    print(f"Model '{model_name}' loaded with confidence threshold: {model.conf}")
    print(f"Model '{model_name}' classes: {model.names}")  # Print available classes

# Current active model (default to 'drowning' for testing)
ACTIVE_MODEL = 'drowning'
print(f"Initial active model set to: {ACTIVE_MODEL}")

# Drowning detection parameters
DROWNING_THRESHOLD = 0.7  # Threshold for drowning probability
HIGH_RISK_FRAMES = 10  # 10 frames of high risk to trigger alert
high_risk_counter = 0  # Counter for consecutive high-risk frames
RESET_DELAY_FRAMES = 5  # Number of frames to wait before resetting counter
low_risk_counter = 0  # Counter for consecutive low-risk frames
DEBUG_LOGGING = True  # Enable detailed debug logging

# Global variable for a single vertical boundary (fallback)
BOUNDARY_X = 1000

# Global variable for multiple boundary points (list of dictionaries: {x: int, y: int})
BOUNDARY_POINTS = []

# Add global array to store alerts on the server
alert_history = []
MAX_ALERTS = 100  # Maximum number of alerts to store

def calculate_arm_angles(landmarks):
    """Calculate angles between arms and torso."""
    if not landmarks:
        return None
    
    # Get relevant landmarks
    left_shoulder = np.array([landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y])
    right_shoulder = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                             landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y])
    left_elbow = np.array([landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                          landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y])
    right_elbow = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y])
    left_wrist = np.array([landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                          landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y])
    right_wrist = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y])
    
    # Calculate vectors
    left_upper_arm = left_elbow - left_shoulder
    right_upper_arm = right_elbow - right_shoulder
    left_forearm = left_wrist - left_elbow
    right_forearm = right_wrist - right_elbow
    
    # Calculate angles
    left_arm_angle = math.degrees(math.atan2(np.cross(left_upper_arm, left_forearm),
                                           np.dot(left_upper_arm, left_forearm)))
    right_arm_angle = math.degrees(math.atan2(np.cross(right_upper_arm, right_forearm),
                                            np.dot(right_upper_arm, right_forearm)))
    
    return {
        'left_arm_angle': abs(left_arm_angle),
        'right_arm_angle': abs(right_arm_angle)
    }

def check_drowning_behavior(landmarks):
    """Check if the pose indicates drowning behavior based on visible arm positions."""
    if not landmarks:
        return 0.0
    
    try:
        # Get relevant landmarks
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
        right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        
        # Check visibility scores
        left_arm_visible = left_wrist.visibility > 0.5 or left_elbow.visibility > 0.5
        right_arm_visible = right_wrist.visibility > 0.5 or right_elbow.visibility > 0.5
        
        if not (left_arm_visible or right_arm_visible):
            print("No arms clearly visible")
            return 0.0
            
        drowning_prob = 0.0
        visible_limbs = 0
        raised_limbs = 0
        
        # Check left arm
        if left_arm_visible:
            visible_limbs += 1
            # Check if wrist or elbow is raised (above shoulder or in upper part of frame)
            if (left_wrist.visibility > 0.5 and left_wrist.y < 0.5) or \
               (left_elbow.visibility > 0.5 and left_elbow.y < 0.5):
                raised_limbs += 1
                print("Left arm raised detected")
        
        # Check right arm
        if right_arm_visible:
            visible_limbs += 1
            # Check if wrist or elbow is raised (above shoulder or in upper part of frame)
            if (right_wrist.visibility > 0.5 and right_wrist.y < 0.5) or \
               (right_elbow.visibility > 0.5 and right_elbow.y < 0.5):
                raised_limbs += 1
                print("Right arm raised detected")
        
        # Calculate probability based on ratio of raised visible limbs
        if visible_limbs > 0:
            drowning_prob = (raised_limbs / visible_limbs) * 0.9
            
        # Log detection details
        print(f"Visible limbs: {visible_limbs}, Raised limbs: {raised_limbs}")
        print(f"Left arm visible: {left_arm_visible}, Right arm visible: {right_arm_visible}")
        print(f"Left wrist height: {left_wrist.y:.2f}, Right wrist height: {right_wrist.y:.2f}")
        print(f"Calculated drowning probability: {drowning_prob:.2f}")
        
        return drowning_prob
        
    except Exception as e:
        print(f"Error in check_drowning_behavior: {str(e)}")
        return 0.0

def analyze_drowning_sequence(probabilities):
    """Analyze the sequence of drowning probabilities."""
    if not probabilities:
        return False
    
    # Check if we have sustained high probabilities
    high_prob_frames = sum(1 for p in probabilities if p > DROWNING_THRESHOLD)
    return high_prob_frames / len(probabilities) > 0.6  # 60% of frames show high probability

@app.route('/')
def index():
    return render_template('index.html')  # Your main page

@app.route('/settings')
def settings():
    return render_template('settings.html')  # The settings page

@app.route('/waste')
def waste():
    return render_template('waste.html')  # The waste detection page

@app.route('/drowning')
def drowning():
    return render_template('drowning.html')  # The drowning detection page

@socketio.on('set_active_model')
def set_active_model(data):
    """
    Set the current active model based on the page.
    """
    global ACTIVE_MODEL
    model_type = data.get('model', 'default')
    if model_type in models:
        ACTIVE_MODEL = model_type
        print(f"Active model changed to: {ACTIVE_MODEL}")
    else:
        print(f"Model {model_type} not found, using default")
        ACTIVE_MODEL = 'default'

@socketio.on('update_boundary')
def update_boundary(data):
    """
    Fallback event for single boundary value.
    """
    global BOUNDARY_X
    try:
        new_boundary = int(data.get('boundary', 1000))
        BOUNDARY_X = new_boundary
        print("Boundary updated to:", BOUNDARY_X)
        emit('current_boundary', {'boundary': BOUNDARY_X}, broadcast=True)
    except Exception as e:
        print("Error updating boundary:", e)

@socketio.on('update_boundary_points')
def update_boundary_points(data):
    """
    Update the global list of boundary points based on what the settings page sends.
    Expects data in the form: { points: [ {x: <number>, y: <number>}, ... ] }
    """
    global BOUNDARY_POINTS
    try:
        points = data.get('points', [])
        # Validate that each point has x and y
        if points and all('x' in pt and 'y' in pt for pt in points):
            BOUNDARY_POINTS = points
            print("Boundary points updated to:", BOUNDARY_POINTS)
            # Broadcast the updated boundary points to all clients
            emit('boundary_points_updated', {'points': BOUNDARY_POINTS}, broadcast=True)
        else:
            print("Invalid boundary points data received.")
    except Exception as e:
        print("Error updating boundary points:", e)

@socketio.on('request_detection')
def handle_detection_request(data):
    global high_risk_counter, low_risk_counter
    try:
        print("\nProcessing new detection request...")
        # Decode the base64-encoded image from the frontend
        header, encoded = data.split(',', 1)
        npimg = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        
        if frame is None:
            print("Error: Failed to decode image")
            return

        if DEBUG_LOGGING:
            print(f"BEFORE PROCESSING - high_risk_counter: {high_risk_counter}/{HIGH_RISK_FRAMES}")
            print(f"BEFORE PROCESSING - low_risk_counter: {low_risk_counter}/{RESET_DELAY_FRAMES}")

        print(f"Frame shape: {frame.shape}")

        # Get the active model
        model = models.get(ACTIVE_MODEL, models['default'])
        print(f"Using model: {ACTIVE_MODEL}")
        print(f"Model confidence threshold: {model.conf}")
        
        # Run YOLO inference on the frame
        print("Running YOLO inference...")
        results = model(frame)
        result = results[0]
        detections = result.boxes.xyxy.cpu().numpy()
        confidence_scores = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') else [1.0] * len(detections)
        class_ids = result.boxes.cls.cpu().numpy() if hasattr(result.boxes, 'cls') else [0] * len(detections)
        
        print(f"Detections found: {len(detections)}")
        if len(detections) > 0:
            print(f"Confidence scores: {confidence_scores}")
            print(f"Class IDs: {class_ids}")
            print(f"Detection boxes: {detections}")
            # Print class names for detected objects
            for i, class_id in enumerate(class_ids):
                class_name = model.names[int(class_id)]
                print(f"Detected {class_name} with confidence {confidence_scores[i]:.2f}")
        
        # If we're on the drowning page, run pose detection on detected people
        drowning_prob = None
        if ACTIVE_MODEL == 'drowning':
            print("Running pose detection...")
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            height, width = frame.shape[:2]
            print(f"Frame dimensions: {width}x{height}")
            
            pose_results = pose.process(frame_rgb)
            
            if pose_results.pose_landmarks:
                print("Pose landmarks detected")
                # Calculate drowning probability
                drowning_prob = check_drowning_behavior(pose_results.pose_landmarks.landmark)
                print(f"Drowning probability: {drowning_prob:.2f}")
                
                # Check for sustained high risk
                if drowning_prob > DROWNING_THRESHOLD:
                    high_risk_counter += 1
                    low_risk_counter = 0
                    print(f"HIGH RISK DETECTED - Counter: {high_risk_counter}/{HIGH_RISK_FRAMES}")
                    
                    # Explicitly emit alert EXACTLY at 10 high risk frames
                    if high_risk_counter == HIGH_RISK_FRAMES:
                        # Get current time for alert
                        current_time = datetime.now()
                        formatted_time = current_time.strftime("%H:%M:%S")
                        
                        # Create alert data
                        alert_data = {
                            'message': 'Potential drowning detected!',
                            'timestamp': current_time.isoformat(),
                            'formatted_time': formatted_time,
                            'probability': float(drowning_prob),
                            'splash_detected': False
                        }
                        
                        # Add to server-side history
                        alert_history.insert(0, alert_data)
                        # Trim history if needed
                        if len(alert_history) > MAX_ALERTS:
                            alert_history.pop()
                        
                        print("**** ALERT TRIGGERED! Sending alert to client... ****")
                        socketio.emit('detection_alert', alert_data, namespace='/')
                        print("**** Alert sent successfully! ****")
                        high_risk_counter = 0
                else:
                    low_risk_counter += 1
                    print(f"Low risk detected - Low risk counter: {low_risk_counter}/{RESET_DELAY_FRAMES}")
                    
                    if low_risk_counter >= RESET_DELAY_FRAMES:
                        print(f"Risk remained low for {RESET_DELAY_FRAMES} frames - Resetting high risk counter from {high_risk_counter} to 0")
                        high_risk_counter = 0
                        low_risk_counter = 0
            else:
                print("No pose landmarks detected")
                if high_risk_counter > 0:
                    print(f"No pose detected - Counter: {high_risk_counter} (not reset)")
        
        # Prepare detection results for the frontend
        detection_results = []
        for i, det in enumerate(detections):
            detection_results.append({
                'coords': det.tolist(),
                'confidence': float(confidence_scores[i]),
                'class_id': int(class_ids[i])
            })
        
        # Send the detection results to the client
        print("Sending detection results to client...")
        emit('detection_results', {
            'detections': detection_results,
            'drowning_probability': drowning_prob if ACTIVE_MODEL == 'drowning' else None,
            'splash_probability': 0
        })
    except Exception as e:
        print(f"Error in handle_detection_request: {str(e)}")
        emit('error', {'message': str(e)})

@socketio.on('connect')
def handle_connect():
    # Send the current boundary settings to the client when they connect
    emit('current_boundary', {'boundary': BOUNDARY_X})
    emit('boundary_points_updated', {'points': BOUNDARY_POINTS})

if __name__ == '__main__':
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)
