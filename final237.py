
import cv2
import numpy as np
from picamera2 import Picamera2
from picamera2.devices.imx500 import IMX500
from gpiozero import LED, Button
from signal import pause
import time

import argparse
import sys, signal
from functools import lru_cache

# parse command line arguments
parser = argparse.ArgumentParser(description="optical flow with collision detection")
parser.add_argument("--record", action="store_true", help="Enable recording of video output")
args = parser.parse_args()

#Brake Control function
def apply_brakes(): 
    lastp = 0
    t = time.time() #get start time
    con = 0
    # define globals
    global pct
    global rct
    global rtime
    global button
    global but2
    global led
    global ledr
    global buz
    spokehit = 9
    # brake control loop
    while(True):
        lon = 0
        t = time.time()
        tiktime = t - rtime
        if rpm > 10 and tiktime<deadtime: # if rpm is greater than a certain value, and it has been less than a certain amount of time since the last tick
            buz.blink(0.5, 0, 1, False)
            if lon != 1: # Turn motor on 
                led.on()
                lon = 1
            con += 1 # set unspool variable
            lastp = 1
        elif tiktime > 2: # if more than 2 since our last tick (deadtime < 2 )
            lon = 0
            led.off() # turn our motor off
            if(con != 0): # if not previously unspooled
                led.off()
                ledr.blink(0.25, 0, 1, False) # rotate the motor backwards to unspool the brake
                buz.blink(0.25, 0, 1, False)
                con = 0
            else: # if already unspooled, exit braking
                break
                led.off()
            lastp = 2

            
        else: # too slow to activate brakes, or not enough time since last tick, just turn motor off
            long = 0
            led.off()
            lastp = 0

def get_wheel_odometry(): # read wheel speed for Lucas_Kanade
    global rpm 
    # print("rpm", rpm)
    inchpermin = 26 * rpm # approx 26in wheel
    t = time.time()
    global rtime
    if t- rtime > deadtime: # if it has been more than the dead time, wipe the rolling RPM measurment, and return 0
        global rpml
        # print("t rtime", t, rtime)
        rpml = [0,0,0,0,0,0,0,0,0]
        # print("wiping")
        return 0

    if (inchpermin /2362 > 0.2 ): # if we are above the minimum threshold speed for accurate detection
        return inchpermin / 2362 # convert to m/s and return
    return 0 # too slow for a reasonable measurement, return

def setup_camera(): ## camera setup
    picam2 = Picamera2()
    config = picam2.create_preview_configuration()
    picam2.start(config)
    return picam2

def calculate_foe(p0, p1, st):
    A = []
    b = []
    for i, (new, old) in enumerate(zip(p1, p0)):
        if st[i] == 1:
           x, y = old.ravel()
           u, v = new.ravel() - old.ravel()
           A.append([v, -u])
           b.append(v * x - u * y)
    A = np.array(A)
    b = np.array(b)
    if len(A) == 0:
        return None
    # solve least squares problem to find FOE
    foe, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return foe

# p0: current features in frame
# p1: 
def calculate_ttc(p0, p1, st, foe):
    if foe is None:
       return None # handle cases where FOE could not be determined
    ttc_values = []
    foe_x, foe_y = foe.ravel()
    for i, (new, old) in enumerate(zip(p1, p0)):
       if st[i] == 1:
          x, y = old.ravel()
          u, v = new.ravel() - old.ravel() # calculate feature velocity
          # distance from current point to FOE
          dist_to_foe = np.sqrt((x - foe_x)**2 + (y - foe_y)**2)
          # speed towards FOE
          speed_towards_foe = np.sqrt(u**2 + v**2)
          # avoid divide-by-zero
          if speed_towards_foe > 0:
             # ttc = distance / speed
             ttc = dist_to_foe / speed_towards_foe
             ttc_values.append(ttc)
          else:
             ttc_values.append(float('inf'))
    return ttc_values

# calculate the distance to impact for physical decision-making
def calculate_distance_to_impact(ttc_values, speed):
    # speed is measured as meters/second
    distance_values = []

    if speed == 0:
       return [float('inf')] * len(ttc_values) # no impact distance if not moving

    for ttc in ttc_values:
       if ttc != float('inf') and ttc > 0: # ignore infinite or negative values
           distance = speed * ttc
           distance_values.append(distance)
       else:
           distance_values.append(float('inf')) # if ttc is undefined, distance is infinte

    # print(distance_values)
    return distance_values


# dyanmically add new features if needed
def add_new_features(old_features, new_features, min_distance=10):
    if old_features is None:
       return new_features
    if new_features is None:
       return old_features
    # ensure that old_features and new_features are not empty
    old_features = np.array(old_features)
    new_features = np.array(new_features)

    # print("old_features shape: ", old_features.shape)
    # print("new_features shape: ", new_features.shape)

    # list to store newly accepted features
    new_valid_features = []

    # iterate through each new features
    for new_point in new_features:
       # calc distance from new point to old points
       distances = np.linalg.norm(old_features - new_point, axis=(1, 2))

       # check if all distances are greater than min_distance
       if np.all(distances > min_distance):
          new_valid_features.append(new_point)

    if len(new_valid_features) > 0:
       new_valid_features = np.array(new_valid_features).reshape(-1, 1, 2)

       updated_features = np.concatenate((old_features, new_valid_features), axis=0)
    else:
       updated_features = old_features

    return updated_features

def lucas_kanade_optical_flow(picam2):
    feature_params = dict(maxCorners=50, qualityLevel=0.01, minDistance=10, blockSize=7)
    lk_params = dict(winSize=(20, 20), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    color = np.random.randint(0, 255, (50, 3))

    refresh_rate = 5 # refresh rate for adding new features
    # global out
    # find features to track
    old_frame = picam2.capture_array()
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    # get features to p0
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
    # create a mask image for drawing purposes
    mask = np.zeros_like(old_frame, dtype=np.uint8)
    # print("Initial mask type: ", mask.dtype, "shape: ", mask.shape, "unique values: ", np.unique(mask))

    # print(p0.shape)
    mindarray = []
    mindind = 0
    # initialize frame count
    frame_count = 0
    global distmap
    # set time-to-collision threshold to 2s
    ttc_threshold = 1.5

    # trigger collision warning distance threshold in meters
    min_distance_threshold = 2
    prev_dist = 0
    prev_time = 0
    timethresh = 3
    # loop through each videoframe
    while True:
        # need to ensure these are different frames
        frame = picam2.capture_array()
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # nextPts is mx1x2 numpy array, current feature points
        # status is a nx1 numpy array, 1 if feature match found between images, 0 otherwise
        # err is nx1 numpy array, error array
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

        # calculate FOE and TTC
        if p1 is not None and len(p1[st==1]) > 1: # ensure we have at least two points to compute FOE
            foe = calculate_foe(p0[st==1], p1[st==1], st[st==1])
            # calculate ttc
            ttc_values = calculate_ttc(p0[st==1], p1[st==1], st[st==1], foe)

            # IMPLEMENT SPEED ODOMETRY LATER (assume speed = 0 for now)
            current_speed = get_wheel_odometry()

            # compute distance to impact
            distance_values = calculate_distance_to_impact(ttc_values, current_speed)

            if foe is not None:
                foe_x, foe_y = foe.ravel()
                # draw FOE circle for preview
                cv2.circle(frame, (int(foe_x), int(foe_y)), 8, (0, 255, 0), -1) # green circle
                cv2.putText(frame, 'FOE', (int(foe_x) + 10, int(foe_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if ttc_values:
                min_ttc = min(ttc_values)
                # display the min ttc values on the frame
                text_location = (frame.shape[1] - 150, frame.shape[0] - 10)
                cv2.putText(frame, f"MIN TTC: {min_ttc:.2f}s", text_location, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                # check if TTC is below a threshold
                # if min_ttc < ttc_threshold:
                   # print("COLLISION LIKELY! APPLYING BRAKES")
            if distance_values:
                min_distance = min(distance_values)
                text_location = (frame.shape[1] - 250, frame.shape[0] - 20)
                cv2.putText(frame, f"MIN DISTACE: {min_distance:.2f}m", text_location, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # trigger a collision warning if too close
            # print(min_distance)



            # Calculate weighted distance and time between current and previous speed measurment
            avgmin = (prev_dist + min_distance * 2 )/ 3
            prev_dist = min_distance
            global on
            min_time = min(ttc_values)
            avgminT = (prev_time + min_time * 2 )/ 3
            prev_time = min_time
            distmap.append((current_speed, min_distance, min(ttc_values)))
            if avgmin < min_distance_threshold and avgminT < timethresh: # if both distance and time are less than threshold, apply brakes

                # apply brakes
                if on == 1:
                    print("COLLSION COMING, LESS THAN 1.5 meters away! ttcmin", current_speed, avgmin,min(ttc_values))

                    apply_brakes()
            else:
                print ("no coll", current_speed,   avgmin,min(ttc_values))

        if p1 is not None:
            # Select good points
            good_new = p1[st == 1]
            good_old = p0[st == 1]

        
        # draw the tracks
        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel()
            c, d = old.ravel()
            mask = cv2.line(mask, (int(a),int(b)), (int(c), int(d)), color[i].tolist(), 2)
            frame = cv2.circle(frame, (int(a), int(b)), 5, color[i].tolist(), -1)


        img = cv2.add(frame, mask)
        cv2.imshow('frame', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        global terminate
        if terminate: # catch trl+c cleanly
            print(distmap)
            break
        if frame_count % refresh_rate == 0 and frame_count != 0:
            # refresh features
            mask.fill(0) # reset mask
            # new frame snapshot to build features off of
            refresh_frame = picam2.capture_array()
            refresh_frame_gray = cv2.cvtColor(refresh_frame, cv2.COLOR_BGR2GRAY)
            new_p = cv2.goodFeaturesToTrack(refresh_frame_gray, mask=None, **feature_params)
            # print("p0 shape: ", p0.shape)
            # print("new_p shape: ", new_p.shape)

            # dyanmically add new features if needed
            if new_p is not None:
               tracked_features = add_new_features(p0, new_p, min_distance=10)
            else:
               tracked_features = p0
            # limit the total number of features, maxCorners=50
            if len(tracked_features) > 50:
               tracked_features = tracked_features[:50] # keep only the strongest ones
            p0 = tracked_features
            old_gray = refresh_frame_gray.copy()
            frame_count += 1
            continue
            # p0 = add_new_features(frame_gray, good_new, feature_params, mask, feature_threshold)


        # Update the previous frame and points
        old_gray = frame_gray.copy()
        p0 = good_new.reshape(-1, 1, 2) if good_new.size > 0 else np.empty((0, 2))

        # print(p0.shape)
        # print(good_new.shape)
        # print(old_frame.shape)
        # print(mask.shape)


        frame_count += 1 #increment frame count
    
    cv2.destroyAllWindows()             
    picam2.stop() 


    # if args.record:
    #     out.release()
    #     print("video saved as test_output.avi") 
    
def signal_handling(signum,frame):           
    global terminate                         
    terminate = True    
if __name__ == "__main__":
    # set up video recording if enabled
    picam2 = setup_camera()

    #define globals
    global pct
    global distmap
    distmap =[]
    global rct
    global rtime
    global button
    global but2
    global led
    global ledr
    global ltime
    ltime = 0
    rtime = 0
    global deadtime
    deadtime = 3
    pct = 0
    global terminate
    terminate = False   
    debnc =  0.002
    button = Button(23)
    but2 = Button(27)
    led  = LED(20)
    ledr = LED(21)
    global buz
    buz = LED(19)
    spokehit = 3
    global on
    on = 0
    global rpml
    rpml = [0,0,0,0,0,0,0,0,0]
    global rpmlind
    global rpm
    rpm = 0
    global ltick
    # print(out)
    ltick = 0
    rpmlind = 0
    global rint
    rint = []
    def pressed(): ## wheel collision detector. 
        global rtime
        global ltime
        t= time.time()

        interv = t - rtime
        subint = t - ltime
        if subint > debnc: # if we are less than the deboucne value, record the tick
            global rpml
            global rpm
            global rpmlind

            irpm = 60 / (interv * 3)
            if (irpm > 500):
                return  
            rpmlind += 1
            if (rpmlind == 9):
                rpmlind = 0

            rpml[rpmlind] = irpm
            crpm = (sum(rpml) + irpm * 4)/ 13
            rpm = crpm
            inchpermin = rpm * 26
            print("speedis ", inchpermin /2362, "m/s")
            rint.append(rpm)
            global pct
            pct += 1
        
            rtime = t
        ltime  = t
    button.when_pressed = pressed
    def onz(): # global toggle button
        global on
        print("button")
        if on == 0:
            on = 1
        else:
            on = 0
    but2.when_pressed = onz
    on = 0
    signal.signal(signal.SIGINT,signal_handling) 
    lucas_kanade_optical_flow(picam2)