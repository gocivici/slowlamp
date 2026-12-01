import numpy as np
# import matplotlib.pyplot as plt
import cv2 #pip install opencv-python ||| pip3 install opencv-contrib-python==4.4.0.46
import time
import math
import os
import subprocess
from PIL import Image

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from colormath.color_objects import LabColor, sRGBColor
from colormath.color_conversions import convert_color
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

from spiral import drawSpiral

import helper_classes
import kmeans_lab_medoids_spread
from moon_helper import MoonHelper

import threading
import queue
import random
import colour

import cover
import json
import copy


def loadConfig(pathtofile):
    with open(pathtofile, 'r') as file:
            config = json.load(file)
            return config

#load config data json format
configData = loadConfig('integrated/config.json')


using_pi = configData.get("using_pi")
day_length = configData.get("day_length") # minutes
default_animation_fps = configData.get("animation_fps") #inverse seconds
using_HD108 = configData.get("using_HD108")
has_animation = configData.get("has_animation")
diyVersion = configData.get("diyVersion")
display_cv2_window = configData.get("display_cv2_window")
fast_track_count = configData.get("fast_track_count") # number of captures between two saved records

if has_animation:
    import correct_color_HD108
    animation_thread = None

filename_time = datetime.now().strftime("%Y%m%d_%H%M%S")
storage_file = open(f"{filename_time}_fgc_arnab.txt", "w")

stored_traces = []
trace_queue = queue.Queue()
# animation_queue = queue.Queue()

    
moon_interaction_flag = threading.Event()
using_HD108_flag = threading.Event()
recall_range_change_flag = threading.Event()

if using_HD108:
    using_HD108_flag.set()
else:
    using_HD108_flag.clear()

if using_pi:
    # import board
    # import neopixel
    # neopixels = neopixel.NeoPixel(board.D12, 24, brightness=0.2, pixel_order = neopixel.GRBW)

    # neopixel_grid = np.array([np.arange(8), 8+np.arange(8)[::-1], 16+np.arange(8)])

    #------------------------Camera Setup---------------------------------------
    from picamera2 import Picamera2
    if not diyVersion:
        tuning_file_path = configData.get("camera_tuning_file")
        if tuning_file_path != "":
            tuning = Picamera2.load_tuning_file(tuning_file_path) #imx477
            camera = Picamera2(tuning=tuning)
        else: 
            camera = Picamera2()
        # exposure_time = [3000000, 2000000, 1000000, 500000, 250000, 125000, 62500]
        exposure_time = [1000000, 250000, 62500] #for testing
    else:
        camera = Picamera2()
        exposure_time = [62500]

    config = camera.create_still_configuration(main={"format": 'RGB888', "size":  (2028,1520)}, controls={"AwbEnable":0, "AwbMode": 3}) #DaylightMode=4, indoor=3
    camera.configure(config) 

    # camera.resolution= (2028,1520)
    # camera.preview_configuration.main.format = "RGB888"
    # camera.set_controls({'AnalogueGain': 25.0, 'ExposureTime': 22000})
    # camera.start()

    # camera.start(show_preview=False)

    from gpiozero import Button, RotaryEncoder

    # --- Button Callbacks ---
    def trigger_interaction():
        print("Switch ON: 🌙 Activating moon interaction. ")
        moon_interaction_flag.set()    # Changes flag to True

    def trigger_standard():
        print("Switch OFF: Returning to standard animation.")
        moon_interaction_flag.clear()  # Changes flag to False

    def enable_lights():
        print("Switching on HD108")
        using_HD108_flag.set()

    def disable_lights():
        print("Switching off HD108")
        colors_16bit = [(1, 0, 0, 0)]*num_leds
        send_hd108_colors_with_brightness(colors_16bit)
        send_hd108_colors_with_brightness(colors_16bit)
        using_HD108_flag.clear()

    def halt_program():
        pass #todo 
    
    # Initialize the button (assuming GPIO 17 like before)
    button = Button(17)
    button.when_pressed = trigger_interaction
    button.when_released = trigger_standard
    if button.is_pressed:
        trigger_interaction()
    else:
        trigger_standard()

    with_light_button = Button(27)
    with_sensing_button = Button(22)
    with_light_button.when_pressed = enable_lights
    with_light_button.when_released = disable_lights
    # with_sensing_button.when_pressed = enable_program #TODO: give to power management
    with_sensing_button.when_released = halt_program 

    if not with_light_button.is_pressed:
        disable_lights()

    total_rotor_steps = 36 
    rotor_start = RotaryEncoder(5, 6, max_steps=1000)
    rotor_end = RotaryEncoder(23, 24, max_steps=1000)

    def rotor_start_changed():
        print(f"Rotor start changed: {rotor_start.steps}")
        recall_range_change_flag.set()  # Set the event flag when the rotor start changes

    def rotor_end_changed():
        print(f"Rotor end changed: {rotor_end.steps}")
        recall_range_change_flag.set()  # Set the event flag when the rotor end changes

    rotor_start.when_rotated = rotor_start_changed
    rotor_end.when_rotated = rotor_end_changed



if using_HD108:
    import spidev

    with open("slow_lamp_calibration.json") as f:
        cal = json.load(f)


    # --- Option A: full LUT, direct lookup, ~1.5MB in memory ---

    r_full = cal["luts_full"]["red"]
    g_full = cal["luts_full"]["green"]
    b_full = cal["luts_full"]["blue"]


    def correct_full(r, g, b):
        """Direct lookup, no math at runtime."""
        return r_full[r], g_full[g], b_full[b]

    spi = spidev.SpiDev()
    spi.open(0, 0)                                            # Open SPI bus 0, device 0
    spi.max_speed_hz = 15000000                               # Set speed to 10MHz: 32000000 maximum

    def send_hd108_colors_with_brightness(colors_16bit):
        
        data = []
        data.extend([0x00] * 8)  # Start frame: HD108 protocol requires 64-bit start frame before LED data
        
        for led_i, (brightness, r16, g16, b16) in enumerate(list(colors_16bit)):
            brightness, r16, g16, b16 = map(int, (brightness, r16, g16, b16))
            r16, g16, b16 = correct_full(r16, g16, b16)  # Apply calibration LUTs
            # if led_i > 390:
              #  print("int values for LED", led_i, ": ",  brightness, r16, g16, b16)
            # print(int(r16/255), int(g16/255), int(b16/255))
            if brightness <= 0:
                brightness_frame = (1 << 15) | (1 << 10) | (1 << 5) | 1
            else:
                brightness_frame = (1 << 15) | (brightness << 10) | (brightness << 5) | brightness
            
            data.extend([
                (brightness_frame >> 8) & 0xFF, brightness_frame & 0xFF,             # Brightness
                (r16 >> 8) & 0xFF, r16 & 0xFF,             # Blue 16-bit
                (g16 >> 8) & 0xFF, g16 & 0xFF,             # Green 16-bit
                (b16 >> 8) & 0xFF, b16 & 0xFF              # Red 16-bit
            ])
            
        num_end = 2 * (len(colors_16bit) + 1) 
        data.extend([0xFF] * num_end)  # End frame
        spi.writebytes2(data)

if has_animation:
    correct_color_HD108.init(configData.get("led_color_data_folder"))
    moon_helper = MoonHelper("hourly_moon_table_25-26.csv")

cap = None
if not using_pi:
    # Initialize the camera module
    cap = cv2.VideoCapture(0)

    # Check if the camera is initialized correctly
    if not cap.isOpened():
        print("Cannot open camera")
        exit()

led_points = helper_classes.get_led_points_pcb()

num_leds = len(led_points)
base_watt = 70
num_per_group = num_leds//5

header = ["frame"]
for i in range(num_leds):
    header.extend([f"light_{i}_Wt", f"light_{i}_R", f"light_{i}_G", f"light_{i}_B" ])

# white_frame = [[2, 2**16-1, 2**16-1, 2**16-1]]*num_leds

canvas = None
canvas_size = 500
feed_preview_size = 120
color_swatch_size = 40

text_color = (127, 127, 127)
font = cv2.FONT_HERSHEY_SIMPLEX  # Font type
font_scale = 0.5  # Font scale (size)
thickness = 1  # Thickness of the text

previous_img = None
slow_previous_img = None

color_max_distance = 12

trace_length_min = 2
trace_length_max = 5
max_frame_number = 12
fast_tracks = []


def rgb_to_lab(rgb):
    rgb_scaled = sRGBColor(*(rgb), is_upscaled=True) #expects 0~255
    lab_color = convert_color(rgb_scaled, LabColor)
    return (lab_color.lab_l, lab_color.lab_a, lab_color.lab_b)

def get_chroma(rgba): 
    # how saturated or vivid one color is 
    rgb = rgba[:3]
    rgb_scaled = sRGBColor(*[v / 255 for v in rgb], is_upscaled=False)
    lab = convert_color(rgb_scaled, LabColor)
    return (lab.lab_a ** 2 + lab.lab_b ** 2) ** 0.5

def resize_to_max(image, resize_max):
    h, w, = image.shape[:-1]
    if h>w:
        factor = resize_max/h
    else:
        factor = resize_max/w
    image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
    return image

def capture_image():
    global using_pi
    if using_pi:
        frames = []
        camera.start(show_preview=False)
        try: 
            for exp in exposure_time: 
                camera.set_controls({"ExposureTime": exp, "AnalogueGain": 1.0}) 
                # file_name = f"frame_{exp}.jpg"
                time.sleep(0.05)
                frame_plain = camera.capture_array()
                frames.append(frame_plain)
                # cv2.imwrite(file_name, frame_plain)# no saving to memory 
        finally:
            camera.stop()

        mergeMertens = cv2.createMergeMertens()
        fusion_res  = mergeMertens.process(frames)
        frame = np.clip(fusion_res * 255, 0, 255).astype('uint8')
    else:
        ret, frame = cap.read()
    
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB )
    
    return frame

def to_cv2_color(color):
    return (int(color[2]), int(color[1]), int(color[0]))

def get_colors_from_difference(current_img, previous_img, num_colors, separate_vibrant = True):
    #-------------------------Backgorund Substraction-----------------------------------
    # Compare with the previous image
    diff1=cv2.subtract(current_img, previous_img)
    diff2=cv2.subtract(previous_img, current_img)
    diff = diff1+diff2

    #adjustable threshold value original value =13
    diff[abs(diff)<13]=0

    #create mask based on threshold
    gray = cv2.cvtColor(diff.astype(np.uint8), cv2.COLOR_RGB2GRAY) #rgb?
    gray[np.abs(gray) < 5] = 0
    fgmask = gray.astype(np.uint8)

    # morphological closing operation using ellipse
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    morph = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)


    #use the masks to extract the relevant parts from the image
    fgimg = cv2.bitwise_and(current_img,current_img,mask = morph)
    diff_preview = resize_to_max(fgimg, feed_preview_size)

    # cv2.imwrite('substract.png', fgimg)
    #-------------------------Color Detection-----------------------------------
    largest_color = np.array([255, 255, 255])
    vibrant_color = np.array([255, 255, 255])

    # image_rgb = cv2.cvtColor(fgimg,cv2.COLOR_BGR2RGB) #convert to RGB image
    image_rgb = fgimg
    # cv2.imshow("image-rgb", image_rgb)
    # print(f"original : {image_rgb}")
    pixels = image_rgb.reshape(-1, 3)
    # print(f"reshaped : {pixels}")
    imgNoB=pixels[~np.all(pixels == [0, 0, 0], axis=1)]
    # print(f"background removed : {imgNoB}")

    if len(imgNoB.flatten()) <= num_colors * kmeans_lab_medoids_spread.OVERSAMPLE_FACTOR*3: 
        largest_color = np.array([255, 255, 255]).astype(np.uint8)
        vibrant_color = np.array([255, 255, 255]).astype(np.uint8)
        if not separate_vibrant:
            return diff_preview, [largest_color]*(num_colors), [0]*(num_colors)

        return diff_preview, vibrant_color, 0, [largest_color]*(num_colors-1), [0]*(num_colors-1)


    DominantColors, label_counts_sorted = kmeans_lab_medoids_spread.extract_palette(imgNoB, k=num_colors)
    
    k = num_colors # number of clusters
    previous_img = current_img
    #Apply the K-Means clustering

    if not separate_vibrant:
        return diff_preview, DominantColors, label_counts_sorted

    vr_chosen_id = 0
    vr_count = 0
    max_chromma = 0
    for i, (count, rgba_color) in enumerate(zip(label_counts_sorted, DominantColors)):
        chroma = get_chroma(rgba_color)
        if chroma >= max_chromma:
            max_chromma = chroma
            vr_chosen_id = i
            vr_count = count

    vibrant_color = DominantColors[vr_chosen_id]
    largest_color = DominantColors[0]
    lg_count = label_counts_sorted[0]
    # print("selected vibrant color", vibrant_color, "with", vr_count)

    other_colors = []
    other_counts = []
    for i in range(0, len(DominantColors)):
        if i != vr_chosen_id:
            other_colors.append(DominantColors[i])
            other_counts.append(label_counts_sorted[i])

    return diff_preview, vibrant_color, vr_count, other_colors, other_counts

def clean_exit():
    if not using_pi:
    # Release the camera resources
        cap.release()
    # else:
        # neopixels.fill( (0, 0, 0))

    if display_cv2_window:
        cv2.destroyAllWindows()

    if using_HD108:
        colors_16bit = [(1, 0, 0, 0)]*num_leds
        send_hd108_colors_with_brightness(colors_16bit)
        send_hd108_colors_with_brightness(colors_16bit)
        spi.close()

    storage_file.flush()
    storage_file.close()
    exit()

def smart_delay(waitTime_seconds):
    """
    Waits for waitTime_seconds, but breaks early if 'c' is pressed.
    Exits the program if 'q' is pressed,
    Returns True if 'c' was pressed, False if it timed out.
    """

    global display_cv2_window 

    start_time = time.time()

    if display_cv2_window:
    
        while (time.time() - start_time) < waitTime_seconds:
            # 1. Take a 1ms break to check for keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            # 2. Check if the 'c' key was pressed
            if key == ord('c'):
                print("User triggered capture early!")
                return True
                
            # 3. (Optional) Check if 'q' was pressed to exit the app entirely
            if key == ord('q'):
                clean_exit()
    else: 
        if waitTime_seconds > 0:
            time.sleep(waitTime_seconds)

    return False

def display_diagnostic_at_main(canvas, prev_preview, curr_preview, diff_preview, vibrant_color, vr_count, supplemental_colors, supplemental_counts):
        global stored_traces
        
        canvas[0:prev_preview.shape[0], 0:prev_preview.shape[1], ::-1] = prev_preview
        canvas[0:curr_preview.shape[0], prev_preview.shape[1]:prev_preview.shape[1]+curr_preview.shape[1], ::-1] = curr_preview
        canvas[prev_preview.shape[0]:prev_preview.shape[0] + diff_preview.shape[0], 0:prev_preview.shape[1], ::-1] = diff_preview

        feed_preview_y = prev_preview.shape[0] + diff_preview.shape[0]
        feed_preview_x = 0
        for i, (count, center) in enumerate(zip(supplemental_counts, supplemental_colors)):
            print("Supplemental (rgb) ", i, center)
            bgr_color = [center[2], center[1], center[0]]
            y_min = feed_preview_y + i*color_swatch_size
            canvas[y_min:y_min+color_swatch_size, feed_preview_x:feed_preview_x+color_swatch_size] = bgr_color
            canvas = cv2.putText(canvas, f'count {count}', (feed_preview_x+color_swatch_size, y_min+10), font, font_scale, text_color, thickness)
        
        print("Vibrant (rgb) ", vibrant_color)
        bgr_color = [vibrant_color[2], vibrant_color[1], vibrant_color[0]]
        y_min = feed_preview_y + 4*color_swatch_size
        canvas[y_min:y_min+color_swatch_size, feed_preview_x:feed_preview_x+color_swatch_size] = bgr_color
        canvas = cv2.putText(canvas, f'count {vr_count}', (feed_preview_x+color_swatch_size, y_min+10), font, font_scale, text_color, thickness)


        circle_center = (190 + (800-feed_preview_size*2)//2, 250)
        vibrant_radius = 100
        ambient_radius = 190
        angle_per_swatch = 360/24
        for i, trace in enumerate(stored_traces):
            # swatch = trace.paint_trace()
            supp_colors = trace.supplemental_colors
            for j in range(len(supp_colors)):
                r = (ambient_radius-vibrant_radius)//len(supp_colors)*(len(supp_colors)-j) + vibrant_radius
                trace_ambient_color = to_cv2_color(supp_colors[j])
                canvas = cv2.ellipse(canvas,circle_center,(r, r), angle_per_swatch, i*angle_per_swatch, (i+1)*angle_per_swatch,
                                trace_ambient_color, -1)

            trace_vibrant_color = to_cv2_color(trace.main_color)
            canvas = cv2.ellipse(canvas,circle_center,(vibrant_radius, vibrant_radius), angle_per_swatch, i*angle_per_swatch, (i+1)*angle_per_swatch,
                                trace_vibrant_color, -1)
            
            # if i >= 23:
            #     # clear "stored" traces used in diagonstic visualization
            #     stored_traces = []

        largest_color = supplemental_colors[0]
        lg_count = supplemental_counts[0]

        current_ambient_color = to_cv2_color(largest_color)
        current_vibrant_color = to_cv2_color(vibrant_color)

        if (lg_count + vr_count) == 0:
            vr_percent = 0.1
        else:
            vr_percent = vr_count/(lg_count+vr_count)
        
        canvas = cv2.circle(canvas, circle_center, vibrant_radius-40, current_ambient_color, -1)
        canvas = cv2.circle(canvas, circle_center, int((vibrant_radius-40)*vr_percent**(0.5)), current_vibrant_color, -1)
        
        cv2.imshow('frame', canvas)

        return canvas

def dominantColor(deadline, is_slow_track = False):
    # time.sleep(waitTime)
    global previous_img, stored_traces, canvas, slow_previous_img

    if previous_img is None:
        previous_img = capture_image()
        print("taking first picture")
        slow_previous_img = copy.copy(previous_img)

    waitTime = max(0, deadline - time.time())

    print("Waiting seconds or a 'c' key press:", waitTime)
    user_triggered = False
    if waitTime > 0:
        user_triggered = smart_delay(waitTime)

    # Get the current time in seconds since the epoch
    start_time_seconds = time.time()

    if display_cv2_window:
        canvas = np.ones((500, 800, 3)).astype(np.uint8)

    if is_slow_track:
        prev_preview = resize_to_max(slow_previous_img, feed_preview_size)
    else:
        prev_preview = resize_to_max(previous_img, feed_preview_size)

    # Capture the new image
    current_img = capture_image()
    curr_preview = resize_to_max(current_img, feed_preview_size)

    print("taking second picture")
    
    if user_triggered:
        current_img_bgr = cv2.cvtColor(current_img, cv2.COLOR_RGB2BGR )
        # cv2.imwrite('curim.png', current_img_bgr)
        filename_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f'curim_{filename_time}.png', current_img_bgr)
        print("saved current image", f'curim_{filename_time}.png')
    

    needed_clusters = 5

    if is_slow_track:
        diff_preview, vibrant_color, vr_count, supplemental_colors, supplemental_counts = get_colors_from_difference(current_img, slow_previous_img, needed_clusters)
    else:
        diff_preview, vibrant_color, vr_count, supplemental_colors, supplemental_counts = get_colors_from_difference(current_img, previous_img, needed_clusters)

    if supplemental_counts[0] == 0: #empty clustering 
        if len(stored_traces) > 0:
            # copy the last trace for display (even in slow track??) 
            trace = stored_traces[-1]
        else:
            # will show a blank screen if no previous trace exists in this runtime... 
            # but it shouldn't happen in most cases
            trace = helper_classes.Trace(vibrant_color, vr_count, traces_storing_mode="vaooo", 
                                            supplemental_colors= supplemental_colors, 
                                         supplemental_counts = supplemental_counts)
    else:
        trace = helper_classes.Trace(vibrant_color, vr_count,  
                    traces_storing_mode="vaooo", 
                        supplemental_colors = supplemental_colors,
                        supplemental_counts = supplemental_counts )
    
    stored_traces.append(trace)
    if not user_triggered:
        storage_file.writelines([trace.print_trace()])
        storage_file.flush()
    if has_animation:
        trace_queue.put(trace)
    if len(stored_traces) > 23:
        stored_traces = stored_traces[-23:]

    if display_cv2_window:
        canvas = display_diagnostic_at_main(canvas, prev_preview, curr_preview, diff_preview, vibrant_color, vr_count, supplemental_colors, supplemental_counts)

    if not user_triggered and is_slow_track:
        record = [tuple(vibrant_color), vr_count,
            tuple(supplemental_colors[0]), supplemental_counts[0], tuple(supplemental_colors[1]), supplemental_counts[1],
            tuple(supplemental_colors[2]), supplemental_counts[2], tuple(supplemental_colors[3]), supplemental_counts[3], int(time.time()//3600)]
        print("[SAVED] record: ", record)
        cover.save(*record, isFastTrack=False)
        # existing_record_colors.append([record[0], record[2], record[4], record[6], record[8]])
        # existing_record_counts.append([record[1], record[3], record[5], record[7], record[9]])
        # existing_hours.append(record[10])

    previous_img = current_img
    if is_slow_track:
        slow_previous_img = current_img

    time_elapsed = time.time() - start_time_seconds  
    return (supplemental_colors[0], supplemental_counts[0]), (vibrant_color, vr_count), time_elapsed, user_triggered


def saveColor(color_array, filename = "archive.png"):
    color = tuple(map(int, color_array))
    # print(color)
    if os.path.exists(filename):
        img = Image.open(filename)
        existing_pixels = [px for px in img.getdata() if px != (0, 0, 0, 0)]
    else:
        existing_pixels = []

    # Append new color
    existing_pixels.append(color)
    # print(existing_pixels)

    # Set fixed number of columns
    columns = 24
    total_pixels = len(existing_pixels)

    # Calculate required number of rows
    rows = math.ceil(total_pixels / columns)

    # Pad pixel data with black pixels if necessary to fill the last row
    # padding = rows * columns - total_pixels
    # if padding > 0:
    #     existing_pixels.extend([(0, 0, 0)] * padding)

    # Create new image with calculated size
    img = Image.new("RGBA", (columns, rows))
    img.putdata(existing_pixels)
    img.save(filename)


def saveComposition(largest_color_count, vibrant_color_count, file_prefix = "composition_"):
    filename_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_file = f"{file_prefix}{filename_time}.png"
    lg_color, lg_count = largest_color_count
    vr_color, vr_count = vibrant_color_count
    if (lg_count + vr_count) == 0:
        vr_percent = 0.1
    else:
        vr_percent = vr_count/(lg_count+vr_count)
    img_size = 100
    radius = int(np.sqrt(vr_percent*img_size**2/np.pi).round())
    canvas = np.ones((img_size, img_size, 4)).astype(np.uint8)
    canvas[:, :, 0] = lg_color[2]
    canvas[:, :, 1] = lg_color[1]
    canvas[:, :, 2] = lg_color[0]
    canvas[:, :, 3] = lg_color[3]
    print(vr_color, vr_count)
    canvas = cv2.circle(canvas, (img_size//2, img_size//2), radius, 
                        (int(vr_color[2]), int(vr_color[1]), int(vr_color[0]), int(vr_color[3])), thickness=-1)
    cv2.imwrite(image_file, canvas)

def capture_thread_target():
    global canvas
    if display_cv2_window:
        # display some stuff
        canvas = np.ones((500, 800, 3)).astype(np.uint8)
        cv2.imshow('frame', canvas)

    existing_data = cover.retrieve()
    if len(existing_data) == 0:
        print("No existing data found. Starting birth sequence.")
        if using_HD108_flag.is_set():
            colors_16bit = [(6, 2**16-1, 2**16-1, 2**16-1)]*num_leds
            send_hd108_colors_with_brightness(colors_16bit)
            send_hd108_colors_with_brightness(colors_16bit)

        dominantColor(time.time() + 5, is_slow_track=True)  # Capture an initial image to establish a baseline

        if using_HD108_flag.is_set():
            colors_16bit = [(1, 0, 0, 0)]*num_leds
            send_hd108_colors_with_brightness(colors_16bit)
            send_hd108_colors_with_brightness(colors_16bit)

        dominantColor(time.time() + 5, is_slow_track=True) # Capture a second image for animation to start with
    else: 
        print("Existing data found. Starting from last known state.")

        record = existing_data[-1]  # Get the last record
        trace = helper_classes.Trace(record["vc"], record["vc_px"], 
                                    traces_storing_mode="vaooo", 
                                    supplemental_colors= [record["ac1"], record["ac2"], record["ac3"], record["ac4"]], 
                                    supplemental_counts = [record["ac1_px"], record["ac2_px"], record["ac3_px"], record["ac4_px"]]) 
        trace_queue.put(trace)  
        # Let the animation thread take this queue 

        # if using_HD108_flag.is_set():
        #     colors_16bit = [(1, 0, 0, 0)]*num_leds
        #     send_hd108_colors_with_brightness(colors_16bit)
        #     send_hd108_colors_with_brightness(colors_16bit)

    cycle_len = day_length * 60
    interval = cycle_len / fast_track_count
    cycle_start = time.time()

    while True:
        for i in range(1, fast_track_count):
            deadline = cycle_start + i * interval
            dominantColor(deadline, is_slow_track=False)

        deadline = cycle_start + cycle_len
        largest_color, vibrant_color, time_elapsed, user_triggered = dominantColor(deadline, is_slow_track=True)

        photo_time = time.time() - time_elapsed
        if user_triggered:      # triggered early by the user (small tolerance)
            cycle_start = photo_time          # restart the cycle from here
        else:
            cycle_start += cycle_len          # stay on the fixed grid

        # print("color profile: largest_color, vibrant_color")
        # print(largest_color, vibrant_color)
        if diyVersion:    
            currentData = cover.retrieve()
            spiralImage = drawSpiral(currentData)
            cv2.imwrite("spiral.png", spiralImage)
            cmd = ["sudo", "fbi", "-T", "1", "-d", "/dev/fb0", "--noverbose", "-a", "spiral.png"]
            subprocess.run(cmd, check=True)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            return
        
def init_tracks(trace, tracks):
    # Calculate center of all LEDs for vibrant cluster
    center_x = np.mean(led_points[:, 0])
    center_y = np.mean(led_points[:, 1])

    # Generate random centroids around the vibrant center for other clusters
    # Use a reasonable radius based on the spread of LEDs
    spread = max(np.std(led_points[:, 0]), np.std(led_points[:, 1]))
    radius = spread * 0.8  # Adjust this factor as needed
    
    other_centers = []
    for i in range(4):
        angle = (2 * np.pi * i / 4) + random.uniform(-np.pi/8, np.pi/8)  # Add some randomness
        offset_x = radius * np.cos(angle)
        offset_y = radius * np.sin(angle)
        center = np.array([center_x + offset_x, center_y + offset_y])
        other_centers.append(center)

    for j, (color, count) in enumerate(zip(trace.supplemental_colors, trace.supplemental_counts)):
        track = helper_classes.ColorTrack(color, count, base_watt, position_group=j)
        track.centroid = other_centers[j]
        tracks.append(track) 

def generate_frame_from_trace_tracks(trace, tracks):

    n, m = len(tracks), len(trace.supplemental_colors)
    cost_matrix = np.full((n, m), np.inf)
    
    other_centroids = []
    for i, track in enumerate(tracks):
        other_centroids.append(led_points[np.random.choice(track.position, 1)])
        for j, color in enumerate(trace.supplemental_colors):
            track_lab_color = rgb_to_lab(track.color)
            new_lab_color = rgb_to_lab(color)
            dist = np.linalg.norm(np.array(track_lab_color)-np.array(new_lab_color))
            # print(dist)
            cost_matrix[i, j] = dist
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Update matched tracks (after linear sum assignment)
    for i, j in zip(row_ind, col_ind):
        tracks[i].update_color(trace.supplemental_colors[j], trace.supplemental_counts[j])
        
    
    counts = np.array([trace.main_count]+[c for c in trace.supplemental_counts])
    print("main_count", trace.main_count)
    print("counts", counts)
    total_count = np.sum(counts)
    if total_count == 0:
        row_data = np.zeros((num_leds*4 + 1))
        row_data[0] = int(time.time()) # frame place holder
        return helper_classes.convert_frame_to_oklab(row_data)

    counts_percentage = counts/total_count
    max_count_percentage = np.max(counts_percentage)
    light_counts = np.clip((counts_percentage/max_count_percentage*num_per_group), 1, num_per_group).astype(np.int32)
    print(light_counts)
    # vibrant_count = main_count/np.sum(np.array([color[0] for color in supp_colors_w_count]))*np.sum(light_counts)
    # print(vibrant_count, light_counts)

    assignments, centers = helper_classes.refine_clusters_iteratively(led_points, light_counts,  other_centroids)
    # Print results
    print("Cluster assignments:", assignments)
    print("Cluster centers:", centers)
    
    # Print actual counts per cluster
    all_light_counts = []
    for i in range(5):
        count = assignments.count(i)
        all_light_counts.append(count)
        cluster_name = "vibrant" if i == 0 else f"color_{i}"
        print(f"Cluster {i} ({cluster_name}): {count} LEDs")
    all_light_counts = np.array(all_light_counts)

    total_watts = base_watt*all_light_counts
    watt_percentage = total_watts/np.sum(total_watts)
    track_watts = base_watt*(counts_percentage)/watt_percentage
    assignments_arr = np.array(assignments)

    for i, track in enumerate(tracks):
        assigned_indices = np.where(assignments_arr == i+1)[0]
        track.update_position(assigned_indices)
        # track.watt = int(base_watt/light_counts[i]*(1+(watt_percentage[i]-counts_percentage[i])/counts_percentage[i]))
        track.watt = int(track_watts[i+1])
        print(track.position, "watt", track.watt)

    row_data = np.zeros((num_leds*4 + 1))
    # print(row_data)
    for i, track in enumerate(tracks):
        row_data[0] = int(time.time()) # frame place holder
        for pos in track.position:
            light_index = pos
            light = f"light_{light_index}_"
            # print(header.index(light+"Wt"))
            row_data[header.index(light+"Wt")] = track.watt
            row_data[header.index(light+"R")] = track.color[0]/255
            row_data[header.index(light+"G")] = track.color[1]/255
            row_data[header.index(light+"B")] = track.color[2]/255
    
    main_watt = np.sum(track_watts)*trace.main_count/np.sum(np.array(trace.supplemental_counts))
    print(main_watt)
    
    for pos in np.where(assignments_arr == 0)[0]:
        light_index = pos
        light = f"light_{light_index}_"
        row_data[header.index(light+"Wt")] = main_watt
        row_data[header.index(light+"R")] = trace.main_color[0]/255
        row_data[header.index(light+"G")] = trace.main_color[1]/255
        row_data[header.index(light+"B")] = trace.main_color[2]/255

    # writer.writerows([row_data])

    return helper_classes.convert_frame_to_oklab(row_data)
    
def interpolate_two_frames(key_frame1, key_frame2, animation_length):
    if animation_length <= 0:
        animation_plan = np.zeros((1, len(key_frame1)))
        return animation_plan

    key_frames = np.stack([key_frame1, key_frame2], axis = 0)

    frame_indices = key_frames[:, 0]
    animation_plan = np.zeros((animation_length, len(key_frame1)))
    time_arr = np.linspace(frame_indices[0], frame_indices[-1]+1, animation_length) 

    for i in range(1, len(key_frame1), 4):
        # print("LED:", (i-1)//4)
        watt = key_frames[:, i]
        l = key_frames[:, i+1]
        a = key_frames[:, i+2]
        b = key_frames[:, i+3]

        l_full = helper_classes.interpolate_stretched(frame_indices, l, time_arr)
        a_full = helper_classes.interpolate_stretched(frame_indices, a, time_arr)
        b_full = helper_classes.interpolate_stretched(frame_indices, b, time_arr)
        oklab_full = np.stack([l_full, a_full, b_full], axis = 1)
        # print("oklab_full.shape", oklab_full.shape)

        # lab_full = [] 
        # for flab in oklab_full:
        #     
        #     color_lab = colour.convert(flab, "Oklab", "CIE Lab")
        #     lab_full.append(color_lab)

        # lab_full = np.array(lab_full)

        rgb_full = helper_classes.oklab_to_srgb_255(oklab_full)
        # print(rgb_full[0])
        
        #TODO: not color correcting yet
        # input_pixels = correct_color_HD108.correct_color_from_lab(lab_full)
        # print(input_pixels[0])
        input_pixels = np.clip(rgb_full*255, 0, 2**16-1).round()
        # print(input_pixels[0])

        input_brightness = np.clip((watt/base_watt)*10, 1, 6)
        animation_brightness = helper_classes.interpolate_stretched(frame_indices, input_brightness, time_arr)

        animation_plan[:, i] = animation_brightness
        animation_plan[:, i+1 : i+4] = input_pixels
    
    return animation_plan
    
def animation_thread_target():
    global trace_queue, df_hourly_moon
    tracks = [] #num = 5
    start_keyframe = None
    target_keyframe = None
    progress = 0
    animation_length = 0
    animation_plan = None
    animation_fps = default_animation_fps
    last_interaction_flag = False
    last_interaction_time = 0
    # num_records_matched = 0
    min_animation_length = 4
    is_running_live = True
    moon_queue = queue.Queue()

    while True:
        if moon_interaction_flag.is_set():
            current_time = datetime.fromtimestamp(time.time(), tz=ZoneInfo("America/Vancouver"))
            illum, trend = moon_helper.get_illumination_and_trend(current_time)
            moon_frame = moon_helper.generate_moon_frame(illum, trend)
            if not last_interaction_flag or time.time()//3600 != last_interaction_time \
                    or recall_range_change_flag.is_set():
                last_interaction_time = time.time()//3600
                recall_range_change_flag.clear()
                # if new interaction
                #load the up-to-date cover image
                cover_img = "archive.png"
                # cover_start_time = datetime.strptime("2025-11-11 00:53:34", "%Y-%m-%d %H:%M:%S") 
                data = cover.retrieve(filename=cover_img)

                if len(data) == 0:
                    print("🌙 empty archive cover image")
                    if using_HD108_flag.is_set():
                        send_hd108_colors_with_brightness(moon_frame)
                        send_hd108_colors_with_brightness(moon_frame)
                        time.sleep(2)
                    continue

                cover_start_time = datetime.fromtimestamp(data[0]["timestamp"]*3600, tz=ZoneInfo("America/Vancouver"))
                print("🌙 archive cover image start time: ", cover_start_time)

                existing_record_colors = []
                existing_record_counts = []
                existing_hours = []
                data_start = 0
                data_end = len(data)
                if using_pi: 
                    data_start = int(rotor_start.steps/total_rotor_steps*len(data))
                    # Do I add 1 here???
                    data_end = 1 + int(rotor_end.steps/total_rotor_steps*len(data))
                for record in data[data_start:data_end]:
                    existing_record_colors.append([record["vc"], record["ac1"], record["ac2"], record["ac3"], record["ac4"]])
                    existing_record_counts.append([record["vc_px"], record["ac1_px"], record["ac2_px"], record["ac3_px"], record["ac4_px"]])
                    existing_hours.append(record["timestamp"])

                if len(existing_hours)>0:
                    ## Match the current illumation and change 
                    existing_data_indices = moon_helper.find_matched_indices(current_time, existing_hours)
                    if using_HD108_flag.is_set():
                        # match the illuminance here... 
                        send_hd108_colors_with_brightness(moon_frame)
                        send_hd108_colors_with_brightness(moon_frame)
                    if len(existing_data_indices) > 0:
                        # New valid moon interaction; see scenario A in diagram
                        print("🌙 new valid moon interaction")
                        # animate through the historical data
                        with moon_queue.mutex:
                            moon_queue.queue.clear()
                        for matched_i in existing_data_indices:
                            trace = helper_classes.Trace(existing_record_colors[matched_i][0], existing_record_counts[matched_i][0], 
                                                        traces_storing_mode="vaooo", 
                                                        supplemental_colors= existing_record_colors[matched_i][1:], 
                                                        supplemental_counts = existing_record_counts[matched_i][1:]) 
                            moon_queue.put(trace)  
                                   
                        num_records_matched = moon_queue.qsize()
                        is_running_live = False
                        animation_length = int(day_length*60/num_records_matched*animation_fps*0.9) # 0.8 = a pause for computation time
                        if animation_length < min_animation_length:
                            animation_length = min_animation_length
                            animation_fps = (animation_length*num_records_matched)/(day_length*60*0.9)
                        tracks = [] #num = 5
                        start_keyframe = None
                        target_keyframe = None
                        progress = 0
                        animation_plan = None
                    else:
                        #no data to display - return to live mode; see scenario B in diagram
                        print("🌙 no moon data to display - return to live mode")
                        animation_plan = None
                        is_running_live = True
                else:
                    print("🌙 empty record image")
                    if using_HD108_flag.is_set():
                        #could match the illuminance here also? ... 
                        send_hd108_colors_with_brightness(moon_frame)
                    
            # stay in moon interaction that's already setup; see scenario C in diagram
            last_interaction_flag = True
        else:
            if last_interaction_flag:
                # newly stopped moon interaction, see scenario D in diagram
                print("newly stopped moon interaction")
                with moon_queue.mutex:
                    moon_queue.queue.clear()
                # only take the most recent trace from the live capture
                # ignore the backlog 
                item = None
                while not trace_queue.empty():
                    try:
                        item = trace_queue.get_nowait()
                    except queue.Empty:
                        break
                if item is not None:
                    trace_queue.put(item)
                animation_plan = None
                progress = 0
            # stay in live mode, see scenario E in diagram
            last_interaction_flag = False
            is_running_live = True
            animation_fps = default_animation_fps
            num_records_matched = 0

        # Diagram moon_mode and live_mode
        if animation_plan is None or progress >= len(animation_plan):
            no_incoming_data = False
            if is_running_live:
                no_incoming_data = trace_queue.empty()
            else:
                no_incoming_data = moon_queue.empty()
            if no_incoming_data:
                # hold last frame until mode switch or new trace enters
                # MA and LA in diagrams
                # print("hold last frame until mode switch or new trace enters")
                time.sleep(1/animation_fps)
                continue 
            else:
                print("has incoming data")
                if start_keyframe is None:
                    if is_running_live:
                        trace = trace_queue.get()
                    else:
                        trace = moon_queue.get()
                    init_tracks(trace, tracks)
                    start_keyframe = generate_frame_from_trace_tracks(trace, tracks)
                    print("start keyframe generated")
                    no_next_keyframe = False
                    if is_running_live:
                        no_next_keyframe = trace_queue.empty()
                    else:
                        no_next_keyframe = moon_queue.empty()
                    if no_next_keyframe:
                        # display current frame until mode switch or new trace enters 
                        # MC and LC in diagrams
                        print("display current frame until mode switch or new trace enters")
                        hold_plan = interpolate_two_frames(start_keyframe, start_keyframe, 3)
                        f = hold_plan[0]
                        frame = f[1:].reshape(-1, 4)
                        if using_HD108_flag.is_set():
                            #TODO: This is not showing actually -- how about now? 
                            send_hd108_colors_with_brightness(frame)
                            send_hd108_colors_with_brightness(frame)
                        time.sleep(1/animation_fps)
                        continue
                # make target keyframe
                # MB and LB in diagrams
                if is_running_live:
                    trace = trace_queue.get()
                else:
                    trace = moon_queue.get()
                # print("tracks", tracks)
                target_keyframe = generate_frame_from_trace_tracks(trace, tracks)
                # animation_fps = default_animation_fps
                if is_running_live:
                    animation_length = int(day_length*60/fast_track_count*animation_fps*0.8) # 0.8 = a pause for computation time
                print("animation length", animation_length, "animation_fps", animation_fps)
                progress = 0
                animation_plan = interpolate_two_frames(start_keyframe, target_keyframe, animation_length)
                start_keyframe = target_keyframe
        else:
            f = animation_plan[progress]
            frame = f[1:].reshape(-1, 4)
            if using_HD108_flag.is_set():
                send_hd108_colors_with_brightness(frame)
            progress += 1
            if is_running_live:
                if trace_queue.empty():
                    # LD in live_mode diagram
                    # proceed at normal speed
                    print("---------- proceed at normal speed", progress)
                    time.sleep(1/animation_fps)
                else: 
                    # rushing - has incoming live data
                    #LE in live_mode diagram
                    print("---------- rushing", progress)
                    time.sleep(1/15) # rushing 
            else:
                #MD in moon_mode diagram
                print("🌙 ---------- (moon) proceed at normal speed", progress)
                time.sleep(1/animation_fps)
        continue

if has_animation:        
    # capture_thread = threading.Thread(target=capture_thread_target) # QObject::startTimer: Timers cannot be started from another thread
    animation_thread = threading.Thread(target=animation_thread_target, daemon=True)

    # capture_thread.start()
    animation_thread.start()

capture_thread_target()

print("Main: All threads finished.")

clean_exit()
