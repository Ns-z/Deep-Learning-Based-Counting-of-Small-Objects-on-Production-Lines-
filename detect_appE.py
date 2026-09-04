#----------------------------------------------
#--- Author         : Enes Gazioglu
#--- Date           : 22.06.2024
#----------------------------------------------


#!/usr/bin/env python
# coding: utf-8

# In[3]:
import os
import cv2
import numpy as np

from gpiostepper import Stepper
import tkinter as tk
from tkinter import simpledialog, filedialog, messagebox
import cv2
import PIL.Image, PIL.ImageTk
import os
import shutil
import time
import xml.etree.ElementTree as ET
from picamera2 import Picamera2
import threading
import tensorflow as tf
from tensorflow.lite.python.interpreter import Interpreter
from zipleme import split_and_zip_data
# In[2]:


number_of_steps = 32
step_motor = Stepper(
    motor_pins=[19, 20, 26, 21], 
    number_of_steps = number_of_steps,
    step_sequence = [
    [1,0,1,0],
    [1,0,0,1],
    [0,1,0,1],
    [0,1,1,0] ])

   
# In[9]:


class ObjectDetectionInterface:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.geometry("1280x720")

        self.picam2 = Picamera2()
        self.camera_enabled = False
        self.object_count = 0
        
        # Create a canvas that can fit the above video source size
        self.canvas = tk.Canvas(window, width=640, height=480)
        self.canvas.grid(row=0, column=0, rowspan=10, padx=10, pady=10)

        # Create frames and buttons on the right side
        button_frame = tk.Frame(window)
        button_frame.grid(row=0, column=1, rowspan=10, padx=10, pady=10, sticky="n")

        # Import model frame
        self.label_import = tk.Label(button_frame, text="Import Model")
        self.label_import.pack(pady=5)
        self.btn_import = tk.Button(button_frame, text="Browse", width=20, command=self.import_model)
        self.btn_import.pack(pady=5)

        # Display models frame
        self.label_models = tk.Label(button_frame, text="Available Models")
        self.label_models.pack(pady=5)
        self.models_list = tk.Listbox(button_frame, selectmode=tk.SINGLE, width=30)
        self.models_list.pack(pady=5)
        self.btn_select_model = tk.Button(button_frame, text="Select Model", width=20, command=self.select_model)
        self.btn_select_model.pack(pady=5)

        # Export data frame
        self.btn_export = tk.Button(button_frame, text="Export Data", width=20, command=self.export_data)
        self.btn_export.pack(pady=5)

        # Motor control frame
        self.btn_run_motor = tk.Button(button_frame, text="Run Motor", width=20, command=self.run_motor)
        self.btn_run_motor.pack(pady=5)
        self.btn_stop_motor = tk.Button(button_frame, text="Stop Motor", width=20, command=self.stop_motor)
        self.btn_stop_motor.pack(pady=5)

        # Object count frame
        self.label_count = tk.Label(button_frame, text="Object Count: 0")
        self.label_count.pack(pady=5)
        self.btn_reset_count = tk.Button(button_frame, text="Reset Count", width=20, command=self.reset_count)
        self.btn_reset_count.pack(pady=5)

        # Camera control frame
        self.btn_toggle_camera = tk.Button(button_frame, text="Enable Camera", width=20, command=self.toggle_camera)
        self.btn_toggle_camera.pack(pady=5)

        self.update()

        self.window.mainloop()
    
    def update(self):
        if self.camera_enabled:
            frame = self.picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.photo = PIL.ImageTk.PhotoImage(image = PIL.Image.fromarray(frame))
            self.canvas.create_image(0, 0, image = self.photo, anchor = tk.NW)

        self.window.after(10, self.update)

    def toggle_camera(self):
        if self.camera_enabled:
            self.picam2.stop()
            self.camera_enabled = False
            self.btn_toggle_camera.config(text="Enable Camera")
        else:
            self.picam2.start()
            self.camera_enabled = True
            self.btn_toggle_camera.config(text="Disable Camera")

    def import_model(self):
        model_name = simpledialog.askstring("Model Name", "Enter a name for the model:")
        if not model_name:
            messagebox.showwarning("Input Error", "Please enter a name for the model")
            return

        model_path = filedialog.askopenfilename()
        if not model_path:
            messagebox.showwarning("Input Error", "Please select a model file")
            return

        models_folder = "models"
        os.makedirs(models_folder, exist_ok=True)
        
        model_extension = os.path.splitext(model_path)[1]
        new_model_path = os.path.join(models_folder, model_name + model_extension)
        
        shutil.copy(model_path, new_model_path)
        
        messagebox.showinfo("Model Imported", f"Model imported and renamed to: {new_model_path}")

        self.update_model_list()

    def update_model_list(self):
        self.models_list.delete(0, tk.END)
        models_folder = "models"
        if os.path.exists(models_folder):
            for model_file in os.listdir(models_folder):
                model_name = os.path.splitext(model_file)[0]
                self.models_list.insert(tk.END, model_name)
    
    def select_model(self):
        selected_index = self.models_list.curselection()
        if selected_index:
            model_name = self.models_list.get(selected_index)
            messagebox.showinfo("Model Selected", f"Selected Model: {model_name}")
            self.load_model(model_name)

    def load_model(self, model_name):
        model_path = os.path.join("models", model_name + ".tflite")
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.height = self.input_details[0]['shape'][1]
        self.width = self.input_details[0]['shape'][2]

        self.floating_model = (self.input_details[0]['dtype'] == np.float32)

        self.input_mean = 127.5
        self.input_std = 127.5

        self.boxes_idx, self.classes_idx, self.scores_idx = 1, 3, 0

    def export_data(self):
        object_name = simpledialog.askstring("Input", "Enter the name of the object:")
        if not object_name:
            messagebox.showwarning("Input Error", "Please enter the name of the object")
            return

        num_passes = simpledialog.askinteger("Input", "Enter the number of times to pass the object:")
        if not num_passes:
            messagebox.showwarning("Input Error", "Please enter the number of passes")
            return

        video_folder = os.path.join("data", object_name, "videos")
        frames_folder = os.path.join("data", object_name, "frames")
        labeled_folder = os.path.join("data", object_name, "labeled")
        os.makedirs(video_folder, exist_ok=True)
        os.makedirs(frames_folder, exist_ok=True)
        os.makedirs(labeled_folder, exist_ok=True)

        for i in range(num_passes):
            video_path = os.path.join(video_folder, f"{object_name}_{i + 1}.mp4")
            self.capture_video(video_path)
            self.extract_frames(video_path, frames_folder, 10)
        #self.camera_enabled = False
        self.process_all_images(frames_folder, labeled_folder)
        messagebox.showinfo("Process Completed", "Data export and labeling completed.")

    def capture_video(self, video_path):
        self.run_motor()
        #self.picam2.start()
        #self.camera_enabled = True
        self.picam2.start_and_record_video(video_path, duration=10)
        time.sleep(10)
        self.stop_motor()
        self.picam2.stop()

    def extract_frames(self, video_path, output_dir, num_frames):
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return

        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total_frames // num_frames)

        frame_count = 0
        saved_frames = 0

        while saved_frames < num_frames:
            ret, frame = video.read()
            if not ret:
                break

            if frame_count % interval == 0:
                video_name = os.path.splitext(os.path.basename(video_path))[0]
            
                frame_filename = os.path.join(output_dir, f'{video_name}_frame_{saved_frames}.jpg')
                
                cv2.imwrite(frame_filename, frame)
                saved_frames += 1

            frame_count += 1

        video.release()
        print(f'Extracted and saved {saved_frames} frames from {video_path}.')

    def process_all_images(self, folder_path, output_folder, threshold1=50, threshold2=150, offset=25):
        files = os.listdir(folder_path)
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg'))]
        
        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)
            img = cv2.imread(image_path)
            height = img.shape[0]
            width = img.shape[1]
            resized_img = cv2.resize(img, (int(width), int(height)))
            self.somun_bolge(resized_img, image_path, height, width, threshold1, threshold2, offset, output_folder)

    def somun_bolge(self, img, image_path, height, width, threshold1=50, threshold2=150, offset=10, output_folder="annotations"):
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred_img = cv2.GaussianBlur(gray_img, (5, 5), 0)
        edges = cv2.Canny(blurred_img, threshold1, threshold2)
        dilated_edges = cv2.dilate(edges, None, iterations=2)
        eroded_edges = cv2.erode(dilated_edges, None, iterations=1)
        _, thresholded_img = cv2.threshold(eroded_edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresholded_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            x -= offset
            y -= offset
            w += 2 * offset
            h += 2 * offset

            result_img = img.copy()
            #cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            self.save_annotation_to_xml(image_path, (x, y, w, h), output_folder, height, width)
            
            labeled_image_path = os.path.join(output_folder, f"{os.path.basename(image_path)}")
            cv2.imwrite(labeled_image_path, result_img)
            zip_name ="bolt.zip"
            split_and_zip_data(output_folder, zip_name)
        else:
            print("Somun bölgesi bulunamadı.")

    def save_annotation_to_xml(self, image_path, bounding_box, output_folder, height, width):
        image_file_name = os.path.basename(image_path)
        image_name, _ = os.path.splitext(image_file_name)

        annotation_root = ET.Element("annotation")
        ET.SubElement(annotation_root, "filename").text = image_file_name
        source_elem = ET.SubElement(annotation_root, "source")
        ET.SubElement(source_elem, "database").text = "Unknown"

        size_elem = ET.SubElement(annotation_root, "size")
        ET.SubElement(size_elem, "width").text = str(width)
        ET.SubElement(size_elem, "height").text = str(height)
        ET.SubElement(size_elem, "depth").text = "3"

        ET.SubElement(annotation_root, "segmented").text = "0"
        object_elem = ET.SubElement(annotation_root, "object")
        ET.SubElement(object_elem, "name").text = "somun"
        ET.SubElement(object_elem, "pose").text = "Unspecified"
        ET.SubElement(object_elem, "truncated").text = "0"
        ET.SubElement(object_elem, "difficult").text = "0"
        
        bndbox_elem = ET.SubElement(object_elem, "bndbox")
        ET.SubElement(bndbox_elem, "xmin").text = str(bounding_box[0])
        ET.SubElement(bndbox_elem, "ymin").text = str(bounding_box[1])
        ET.SubElement(bndbox_elem, "xmax").text = str(bounding_box[0] + bounding_box[2])
        ET.SubElement(bndbox_elem, "ymax").text = str(bounding_box[1] + bounding_box[3])

        tree = ET.ElementTree(annotation_root)

        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        output_file_path = os.path.join(output_folder, f"{image_name}.xml")
        tree.write(output_file_path)

    def run_motor(self):
        # Placeholder for motor start logic
        self.condition = True
        loop_thread = threading.Thread(target=self.motor_loop)
        loop_thread.start()
        print("Motor started")

    def stop_motor(self):
        # Placeholder for motor stop logic
        self.condition = False
        print("Motor stopped")

    def reset_count(self):
        self.object_count = 0
        self.label_count.config(text="Object Count: 0")
        
    def motor_loop(self):
        while self.condition:
            step_motor.step_number = ((step_motor.step_number + 1) % step_motor.number_of_steps)
            step_motor.step_motor()
            pass
    def run_counting(self):
        #imH=480
        #imW=640

        if not hasattr(self, 'interpreter'):
            messagebox.showwarning("Model Error", "No model loaded. Please select a model first.")
            return

        self.reset_count()

        self.picam2.start()
        self.run_motor()
    
        self.camera_enabled = True
        self.count_objects(imW, imH)  # imW ve imH değerlerini count_objects fonksiyonuna aktar

        self.picam2.stop()
        self.stop_motor()
        self.camera_enabled = False

    def count_objects(self, imW, imH):  # imW ve imH parametre olarak eklenmeli
        min_conf_threshold = 0.99
        tracked_objects = []
        next_id = 0
    
        def calculate_iou(box1, box2):  # calculate_iou fonksiyonu count_objects fonksiyonu içine alındı
            x1, y1, w1, h1 = box1
            x2, y2, w2, h2 = box2

            x_left = max(x1, x2)
            y_top = max(y1, y2)
            x_right = min(x1 + w1, x2 + w2)
            y_bottom = min(y1 + h1, y2 + h2)

            if x_right < x_left or y_bottom < y_top:
                return 0.0

            intersection_area = (x_right - x_left) * (y_bottom - y_top)
            box1_area = w1 * h1
            box2_area = w2 * h2
            union_area = box1_area + box2_area - intersection_area

            ou = intersection_area / union_area
            return iou

        while self.camera_enabled:
            frame = self.picam2.capture_array()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (self.width, self.height))
            input_data = np.expand_dims(frame_resized, axis=0)

        if self.floating_model:
            input_data = (np.float32(input_data) - self.input_mean) / self.input_std

        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()

        detected_boxes = self.interpreter.get_tensor(self.output_details[1]['index'])[0]
        detected_classes = self.interpreter.get_tensor(self.output_details[3]['index'])[0]
        detected_scores = self.interpreter.get_tensor(self.output_details[0]['index'])[0]

        for i in range(len(detected_scores)):
            if detected_scores[i] > min_conf_threshold:
                ymin = int(max(1, (detected_boxes[i][0] * imH)))  # imH kullanıldı
                xmin = int(max(1, (detected_boxes[i][1] * imW)))  # imW kullanıldı
                ymax = int(min(imH, (detected_boxes[i][2] * imH)))  # imH kullanıldı
                xmax = int(min(imW, (detected_boxes[i][3] * imW)))  # imW kullanıldı
                best_iou = 0
                best_id = -1
                for obj_id, (tracked_box, _) in enumerate(tracked_objects):
                    iou = calculate_iou(tracked_box, (xmin, ymin, xmax - xmin, ymax - ymin))
                    if iou > best_iou:
                        best_iou = iou
                        best_id = obj_id

                if best_iou > 0.3:
                    tracked_objects[best_id] = ((xmin, ymin, xmax - xmin, ymax - ymin), tracked_objects[best_id][1])
                else:
                    tracked_objects.append(((xmin, ymin, xmax - xmin, ymax - ymin), next_id))
                    next_id += 1

        self.object_count = len(tracked_objects)
        self.label_count.config(text=f"Object Count: {self.object_count}")    

        
    def __del__(self):
        if self.vid.isOpened():
            self.vid.release()
            


# In[ ]:


# Create a window and pass it to the Application object
window = tk.Tk()
app = ObjectDetectionInterface(window, "Object Detection Interface")
app.update_model_list()  # Populate the model list at startup
window.mainloop()

