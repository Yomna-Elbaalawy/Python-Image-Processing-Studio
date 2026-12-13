import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import cv2
from PIL import Image, ImageTk, ImageFilter, ImageOps, ImageEnhance
from scipy.ndimage import convolve
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os

# Appearance Settings
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("green")

class VisionCraftStudio(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("VisionCraft Pro - Advanced Image Suite")
        self.geometry("1500x900")

        # Core Variables
        self.original_pil = None   
        self.processed_pil = None  
        self.img_path = None
        self.history = []          
        self.orig_history = []     
        
        # Histogram Window Reference
        self.hist_window = None

        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- 1. Top Navigation Bar ---
        self.header = ctk.CTkFrame(self, height=70, corner_radius=0, fg_color="#1a1a1a")
        self.header.grid(row=0, column=0, sticky="ew")
        
        self.logo_label = ctk.CTkLabel(self.header, text="VISION CRAFT", font=ctk.CTkFont(family="Orbitron", size=24, weight="bold"), text_color="#2ecc71")
        self.logo_label.pack(side="left", padx=30)

        self.btn_open = ctk.CTkButton(self.header, text="📂 Import", command=self.open_image, width=100, fg_color="#27ae60", hover_color="#2ecc71")
        self.btn_open.pack(side="left", padx=10)
        
        self.btn_save = ctk.CTkButton(self.header, text="💾 Export", command=self.save_image, width=100, fg_color="#2980b9")
        self.btn_save.pack(side="left", padx=10)
        
        self.btn_reset = ctk.CTkButton(self.header, text="🔄 Reset All", command=self.reset_image, width=100, fg_color="#c0392b")
        self.btn_reset.pack(side="left", padx=10)

        self.info_label = ctk.CTkLabel(self.header, text="Ready to process", text_color="#95a5a6")
        self.info_label.pack(side="right", padx=30)

        # --- 2. Main Workspace ---
        self.workspace = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace.grid(row=1, column=0, sticky="nsew", padx=15, pady=15)
        self.workspace.grid_columnconfigure(0, weight=3)
        self.workspace.grid_columnconfigure(1, weight=1)
        self.workspace.grid_rowconfigure(0, weight=1)

        # --- 2a. Image Display Area ---
        self.image_area = ctk.CTkFrame(self.workspace, fg_color="#121212", corner_radius=15)
        self.image_area.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        
        self.img_tools = ctk.CTkFrame(self.image_area, height=40, fg_color="transparent")
        self.img_tools.pack(fill="x", padx=10, pady=5)
        
        self.btn_undo_filter = ctk.CTkButton(self.img_tools, text="⟲ Undo Last Filter", command=self.undo, width=150, state="disabled", font=ctk.CTkFont(size=12))
        self.btn_undo_filter.pack(side="left", padx=5)

        self.canvas_container = ctk.CTkFrame(self.image_area, fg_color="transparent")
        self.canvas_container.pack(fill="both", expand=True, padx=10, pady=10)
        self.canvas_container.grid_columnconfigure((0, 1), weight=1)
        self.canvas_container.grid_rowconfigure(0, weight=1)

        self.orig_canvas = self.create_image_panel(self.canvas_container, "SOURCE VIEW", 0)
        self.proc_canvas = self.create_image_panel(self.canvas_container, "RESULT VIEW", 1)

        # --- 2b. Toolbox Area ---
        self.toolbox = ctk.CTkFrame(self.workspace, width=350, corner_radius=15)
        self.toolbox.grid(row=0, column=1, sticky="nsew")
        
        self.tool_label = ctk.CTkLabel(self.toolbox, text="TOOLBOX", font=ctk.CTkFont(size=18, weight="bold"))
        self.tool_label.pack(pady=15)

        self.tabview = ctk.CTkTabview(self.toolbox, segmented_button_selected_color="#2ecc71")
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.tab_basic = self.tabview.add("Basic")
        self.tab_enhance = self.tabview.add("Enhance")
        self.tab_advanced = self.tabview.add("Advanced")
        self.tab_color = self.tabview.add("Color")
        self.tab_analysis = self.tabview.add("Analysis") # New Tab for Analysis

        self.build_tabbed_filters()

        # --- 3. Bottom Status Bar ---
        self.status_bar = ctk.CTkLabel(self, text="● System Ready", anchor="w", padx=20, fg_color="#000000", height=30, text_color="#2ecc71")
        self.status_bar.grid(row=2, column=0, sticky="ew")

    def create_image_panel(self, parent, title, col):
        frame = ctk.CTkFrame(parent, fg_color="#1a1a1a", border_width=1, border_color="#333333")
        frame.grid(row=0, column=col, sticky="nsew", padx=5, pady=5)
        lbl = ctk.CTkLabel(frame, text=title, font=ctk.CTkFont(size=12, weight="bold"), text_color="#7f8c8d")
        lbl.pack(pady=5)
        canvas = tk.Canvas(frame, bg="#000000", highlightthickness=0)
        canvas.pack(fill="both", expand=True, padx=5, pady=5)
        canvas.bind("<Configure>", lambda e: self.redraw_all())
        return canvas

    def build_tabbed_filters(self):
        self.add_filter_section(self.tab_basic, "Transforms", [
            ("Grayscale", self.f_grayscale), ("Negative", self.f_negative),
            ("Flip H", self.f_flip_lr), ("Flip V", self.f_flip_tb),
            ("Custom Rotate", self.f_rotate_custom),
            ("Crop", self.f_crop), ("Compress", self.f_compress)
        ])
        
        self.add_filter_section(self.tab_enhance, "Intensity", [
            ("Log Transform", self.f_log), ("Gamma", self.f_gamma_bright),
            ("Contrast Stretch", self.f_contrast_stretch), ("Brightness +", self.f_bright_up),
            ("Brightness -", self.f_bright_down), ("Histogram Eq", self.f_hist_eq)
        ])
        self.add_filter_section(self.tab_enhance, "PIL Effects", [
            ("Blur", self.f_blur), ("Sharpen", self.f_sharpen),
            ("Detail", self.f_detail), ("Contour", self.f_contour),
            ("Edge Enhance", self.f_edge_enhance), ("Edge More", self.f_edge_more),
            ("Emboss", self.f_emboss), ("Find Edges", self.f_find_edges),
            ("Smooth", self.f_smooth), ("Smooth More", self.f_smooth_more),
            ("Max Filter", self.f_max), ("Min Filter", self.f_min),
            ("Median Filter", self.f_median), ("Mode Filter", self.f_mode),
            ("Gaussian Blur", self.f_gaussian_blur), ("Box Blur", self.f_box_blur),
            ("Unsharp Mask", self.f_unsharp)
        ])

        self.add_filter_section(self.tab_advanced, "OpenCV & Kernels", [
            ("Gaussian (cv2)", self.f_cv2_gaussian), ("Median (cv2)", self.f_cv2_median),
            ("Average (cv2)", self.f_cv2_blur), ("Box (cv2)", self.f_cv2_box),
            ("Bilateral", self.f_cv2_bilateral), ("Laplacian", self.f_cv2_laplacian),
            ("Sharpen (cv2)", self.f_cv2_sharpen), ("Sobel H", self.f_sobel_h), 
            ("Sobel V", self.f_sobel_v), ("Edge Detect", self.f_edge_detect),
            ("Sharpen Kernel", self.f_sharpen_kernel), ("Box Kernel", self.f_box_kernel),
            ("Gauss Kernel", self.f_gaussian_kernel), ("Diag Left", self.f_diag_left),
            ("Diag Right", self.f_diag_right)
        ])
        self.add_filter_section(self.tab_advanced, "Frequency & Noise", [
            ("FFT Spectrum", self.f_fft), ("LPF Ideal", self.f_lpf_ideal),
            ("LPF Gaussian", self.f_lpf_gaussian), ("HPF Ideal", self.f_hpf_ideal),
            ("HPF Gaussian", self.f_hpf_gaussian), ("Gaussian Noise", self.f_noise_gaussian),
            ("Salt & Pepper", self.f_noise_snp), ("Random Noise", self.f_noise_random)
        ])

        self.add_filter_section(self.tab_color, "Color Spaces", [
            ("RGB Split", self.f_split_rgb), ("RGB Colored", self.f_rgb_channels),
            ("CMY Space", self.f_cmy), ("HSV Space", self.f_hsv),
            ("Pseudo Color", self.f_pseudo_color)
        ])
        
        # Analysis Tab Content
        self.add_filter_section(self.tab_analysis, "Image Analysis", [
            ("Show Histogram", self.toggle_histogram),
        ])

    def add_filter_section(self, parent, title, buttons):
        frame = ctk.CTkScrollableFrame(parent, label_text=title, height=200)
        frame.pack(fill="x", pady=5, padx=5)
        for name, cmd in buttons:
            btn = ctk.CTkButton(frame, text=name, command=cmd, height=32, fg_color="transparent", border_width=1, border_color="#3d3d3d", hover_color="#2ecc71")
            btn.pack(fill="x", pady=2)

    # --- Logic Methods ---
    def open_image(self):
        path = filedialog.askopenfilename()
        if path:
            self.img_path = path
            self.original_pil = Image.open(path).convert("RGB")
            self.processed_pil = self.original_pil.copy()
            self.history = []
            self.orig_history = []
            self.update_ui_state()
            self.redraw_all()
            self.update_histogram()
            self.info_label.configure(text=f"{self.original_pil.width}x{self.original_pil.height} | {self.original_pil.mode}")

    def save_image(self):
        if self.processed_pil:
            path = filedialog.asksaveasfilename(defaultextension=".png")
            if path: self.processed_pil.save(path)

    def reset_image(self):
        if self.original_pil:
            self.processed_pil = self.original_pil.copy()
            self.history = []
            self.update_ui_state()
            self.redraw_all()
            self.update_histogram()

    def undo(self):
        if self.history:
            self.processed_pil = self.history.pop()
            self.update_ui_state()
            self.redraw_all()
            self.update_histogram()

    def update_ui_state(self):
        self.btn_undo_filter.configure(state="normal" if self.history else "disabled")

    def apply_filter(self, new_pil, status="Applied"):
        if self.processed_pil:
            self.history.append(self.processed_pil.copy())
            if len(self.history) > 20: self.history.pop(0)
        self.processed_pil = new_pil
        self.update_ui_state()
        self.redraw_all()
        self.update_histogram()
        self.status_bar.configure(text=f"● {status}")

    def redraw_all(self):
        self.show_image(self.orig_canvas, self.original_pil)
        self.show_image(self.proc_canvas, self.processed_pil)

    def show_image(self, canvas, pil_img):
        if not pil_img: return
        canvas.update()
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw < 10: return
        img = pil_img.copy()
        img.thumbnail((cw, ch))
        tk_img = ImageTk.PhotoImage(img)
        canvas.delete("all")
        canvas.create_image(cw//2, ch//2, image=tk_img)
        canvas.image = tk_img

    # --- Histogram Logic ---
    def toggle_histogram(self):
        if not self.processed_pil:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
            
        if self.hist_window is None or not self.hist_window.winfo_exists():
            self.hist_window = ctk.CTkToplevel(self)
            self.hist_window.title("Image Histogram Analysis")
            self.hist_window.geometry("800x400")
            self.hist_window.attributes("-topmost", True)
            
            self.hist_fig, self.hist_ax = plt.subplots(figsize=(8, 4))
            self.hist_fig.patch.set_facecolor('#1a1a1a')
            self.hist_ax.set_facecolor('#000000')
            self.hist_ax.tick_params(colors='#bdc3c7', labelsize=8)
            for sp in self.hist_ax.spines.values():
                sp.set_edgecolor('#444444')
            
            self.hist_canvas_widget = FigureCanvasTkAgg(self.hist_fig, master=self.hist_window)
            self.hist_canvas_widget.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
            self.update_histogram()
        else:
            self.hist_window.focus()

    def update_histogram(self):
        if self.processed_pil is None: return
        if self.hist_window is None or not self.hist_window.winfo_exists(): return
        
        self.hist_ax.clear()
        self.hist_ax.set_facecolor('#000000')
        
        if self.original_pil:
            arr_orig = np.array(self.original_pil.convert("L")).flatten()
            self.hist_ax.hist(arr_orig, bins=256, range=(0,256), color='#2ecc71', alpha=0.3, label="Original")
            
        arr_proc = np.array(self.processed_pil.convert("L")).flatten()
        self.hist_ax.hist(arr_proc, bins=256, range=(0,256), color='#3498db', alpha=0.6, label="Processed")
        
        self.hist_ax.legend(fontsize=9, facecolor='#2b2b2b', labelcolor='white')
        self.hist_ax.set_title("Intensity Distribution", color="white", pad=10)
        self.hist_canvas_widget.draw()

    def ask_params(self, title, fields, callback):
        if not self.original_pil: return
        dlg = ctk.CTkToplevel(self)
        dlg.title(title)
        dlg.geometry("400x" + str(150 + len(fields)*80))
        dlg.attributes("-topmost", True)
        ctk.CTkLabel(dlg, text=title, font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        vars = []
        for lbl, default, lo, hi, is_float in fields:
            f = ctk.CTkFrame(dlg)
            f.pack(fill="x", padx=20, pady=5)
            ctk.CTkLabel(f, text=lbl).pack(side="left", padx=10)
            val_var = ctk.DoubleVar(value=default)
            vars.append(val_var)
            val_lbl = ctk.CTkLabel(f, text=str(default), width=50)
            val_lbl.pack(side="right", padx=10)
            def update_lbl(v, l=val_lbl, is_f=is_float):
                l.configure(text=f"{float(v):.2f}" if is_f else str(int(float(v))))
            s = ctk.CTkSlider(f, from_=lo, to=hi, variable=val_var, command=update_lbl)
            s.pack(side="right", fill="x", expand=True)
        def on_apply():
            vals = [v.get() for v in vars]
            dlg.destroy()
            callback(vals)
        ctk.CTkButton(dlg, text="Apply Filter", command=on_apply, fg_color="#2ecc71").pack(pady=20)

    # --- Filter Implementations ---
    def f_grayscale(self):
        if self.original_pil: self.apply_filter(self.original_pil.convert("L"), "Grayscale")

    def f_negative(self):
        if self.original_pil:
            arr = 255 - np.array(self.original_pil)
            self.apply_filter(Image.fromarray(arr.astype(np.uint8)), "Negative")

    def f_split_rgb(self):
        if not self.original_pil: return
        r, g, b = self.original_pil.split()
        zero = r.point(lambda x: 0)
        r_img, g_img, b_img = Image.merge("RGB", (r, zero, zero)), Image.merge("RGB", (zero, g, zero)), Image.merge("RGB", (zero, zero, b))
        combined = Image.new("RGB", (r_img.width*3, r_img.height))
        combined.paste(r_img, (0,0)); combined.paste(g_img, (r_img.width,0)); combined.paste(b_img, (r_img.width*2,0))
        self.apply_filter(combined, "RGB Channels Split")

    def f_flip_lr(self): self.apply_filter(self.original_pil.transpose(Image.FLIP_LEFT_RIGHT), "Flip L-R")
    def f_flip_tb(self): self.apply_filter(self.original_pil.transpose(Image.FLIP_TOP_BOTTOM), "Flip T-B")
    
    def f_rotate_custom(self):
        self.ask_params("Rotate Image", [("Angle (°):", 0, 0, 360, False)], 
                        lambda v: self.apply_filter(self.original_pil.rotate(v[0], expand=True), f"Rotated {int(v[0])}°"))

    def f_log(self):
        img = np.array(self.original_pil.convert("L")).astype(np.float64)
        c = 255 / np.log(1 + np.max(img))
        res = np.clip(c * np.log(1 + img), 0, 255).astype(np.uint8)
        self.apply_filter(Image.fromarray(res), "Log Transform")

    def f_gamma_bright(self):
        self.ask_params("Gamma Transform", [("Gamma (γ):", 0.5, 0.1, 5.0, True)], 
                        lambda v: self.apply_filter(Image.fromarray(np.clip(255 * ((np.array(self.original_pil)/255.0)**v[0]), 0, 255).astype(np.uint8)), f"Gamma {v[0]}"))

    def f_contrast_stretch(self):
        gray = np.array(self.original_pil.convert("L")).astype(np.float64)
        rmin, rmax = gray.min(), gray.max()
        res = np.clip((gray - rmin) * 255.0 / (rmax - rmin), 0, 255).astype(np.uint8)
        self.apply_filter(Image.fromarray(res), "Contrast Stretch")

    def f_bright_up(self):
        self.ask_params("Brightness +", [("Value:", 50, 1, 255, False)], 
                        lambda v: self.apply_filter(Image.fromarray(cv2.add(np.array(self.original_pil), int(v[0]))), "Brightness +"))
    
    def f_bright_down(self):
        self.ask_params("Brightness -", [("Value:", 50, 1, 255, False)], 
                        lambda v: self.apply_filter(Image.fromarray(cv2.subtract(np.array(self.original_pil), int(v[0]))), "Brightness -"))

    def f_hist_eq(self):
        gray = np.array(self.original_pil.convert("L"))
        self.apply_filter(Image.fromarray(cv2.equalizeHist(gray)), "Hist Equalization")

    def f_blur(self): self.apply_filter(self.original_pil.filter(ImageFilter.BLUR), "Blur")
    def f_detail(self): self.apply_filter(self.original_pil.filter(ImageFilter.DETAIL), "Detail")
    def f_contour(self): self.apply_filter(self.original_pil.filter(ImageFilter.CONTOUR), "Contour")
    def f_edge_enhance(self): self.apply_filter(self.original_pil.filter(ImageFilter.EDGE_ENHANCE), "Edge Enhance")
    def f_edge_more(self): self.apply_filter(self.original_pil.filter(ImageFilter.EDGE_ENHANCE_MORE), "Edge Enhance More")
    def f_emboss(self): self.apply_filter(self.original_pil.filter(ImageFilter.EMBOSS), "Emboss")
    def f_find_edges(self): self.apply_filter(self.original_pil.filter(ImageFilter.FIND_EDGES), "Find Edges")
    def f_smooth(self): self.apply_filter(self.original_pil.filter(ImageFilter.SMOOTH), "Smooth")
    def f_smooth_more(self): self.apply_filter(self.original_pil.filter(ImageFilter.SMOOTH_MORE), "Smooth More")
    def f_sharpen(self): self.apply_filter(self.original_pil.filter(ImageFilter.SHARPEN), "Sharpen")
    
    def f_max(self): self.ask_params("Max Filter", [("Size:", 3, 3, 21, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.MaxFilter(int(v[0]) if int(v[0])%2==1 else int(v[0])+1))))
    def f_min(self): self.ask_params("Min Filter", [("Size:", 3, 3, 21, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.MinFilter(int(v[0]) if int(v[0])%2==1 else int(v[0])+1))))
    def f_median(self): self.ask_params("Median Filter", [("Size:", 3, 3, 21, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.MedianFilter(int(v[0]) if int(v[0])%2==1 else int(v[0])+1))))
    def f_mode(self): self.ask_params("Mode Filter", [("Size:", 3, 3, 21, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.ModeFilter(int(v[0]) if int(v[0])%2==1 else int(v[0])+1))))
    def f_gaussian_blur(self): self.ask_params("Gaussian Blur", [("Radius:", 2, 1, 20, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.GaussianBlur(v[0]))))
    def f_box_blur(self): self.ask_params("Box Blur", [("Radius:", 2, 1, 20, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.BoxBlur(v[0]))))
    def f_unsharp(self): self.ask_params("Unsharp Mask", [("Radius:", 2, 1, 10, False), ("Percent:", 150, 1, 500, False), ("Threshold:", 3, 0, 20, False)], lambda v: self.apply_filter(self.original_pil.filter(ImageFilter.UnsharpMask(v[0], v[1], v[2]))))

    def _conv(self, k, name):
        gray = np.array(self.original_pil.convert("L")).astype(float)
        res = np.clip(np.abs(convolve(gray, k)), 0, 255).astype(np.uint8)
        self.apply_filter(Image.fromarray(res), name)

    def f_sobel_h(self): self._conv(np.array([[1,2,1],[0,0,0],[-1,-2,-1]]), "Sobel H")
    def f_sobel_v(self): self._conv(np.array([[1,0,-1],[2,0,-2],[1,0,-1]]), "Sobel V")
    def f_edge_detect(self): self._conv(np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]), "Edge Detect")
    def f_sharpen_kernel(self): self._conv(np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]), "Sharpen Kernel")
    def f_box_kernel(self): self._conv(np.ones((3,3))/9.0, "Box Kernel")
    def f_gaussian_kernel(self): self._conv(np.array([[1,2,1],[2,4,2],[1,2,1]])/16.0, "Gauss Kernel")
    def f_diag_left(self): self._conv(np.array([[1,-1,-1],[1,1,-1],[-1,-1,1]]), "Diag Left")
    def f_diag_right(self): self._conv(np.array([[-1,-1,1],[-1,1,-1],[1,-1,-1]]), "Diag Right")

    def f_cv2_median(self): self.ask_params("CV2 Median", [("Size:", 3, 3, 31, False)], lambda v: self.apply_filter(Image.fromarray(cv2.cvtColor(cv2.medianBlur(np.array(self.original_pil), int(v[0]) if int(v[0])%2==1 else int(v[0])+1), cv2.COLOR_BGR2RGB))))
    def f_cv2_gaussian(self): self.ask_params("CV2 Gauss", [("Size:", 3, 3, 31, False)], lambda v: self.apply_filter(Image.fromarray(cv2.cvtColor(cv2.GaussianBlur(np.array(self.original_pil), (int(v[0]) if int(v[0])%2==1 else int(v[0])+1, int(v[0]) if int(v[0])%2==1 else int(v[0])+1), 0), cv2.COLOR_BGR2RGB))))
    def f_cv2_blur(self): self.ask_params("CV2 Blur", [("Size:", 5, 1, 31, False)], lambda v: self.apply_filter(Image.fromarray(cv2.cvtColor(cv2.blur(np.array(self.original_pil), (int(v[0]), int(v[0]))), cv2.COLOR_BGR2RGB))))
    def f_cv2_box(self): self.ask_params("CV2 Box", [("Size:", 5, 1, 31, False)], lambda v: self.apply_filter(Image.fromarray(cv2.cvtColor(cv2.boxFilter(np.array(self.original_pil), -1, (int(v[0]), int(v[0]))), cv2.COLOR_BGR2RGB))))
    def f_cv2_bilateral(self): self.ask_params("CV2 Bilateral", [("D:", 9, 1, 30, False), ("Color:", 75, 1, 200, False), ("Space:", 75, 1, 200, False)], lambda v: self.apply_filter(Image.fromarray(cv2.cvtColor(cv2.bilateralFilter(np.array(self.original_pil), int(v[0]), v[1], v[2]), cv2.COLOR_BGR2RGB))))
    def f_cv2_laplacian(self): self.apply_filter(Image.fromarray(cv2.convertScaleAbs(cv2.Laplacian(np.array(self.original_pil.convert("L")), cv2.CV_64F))), "Laplacian")
    def f_cv2_sharpen(self): self.apply_filter(Image.fromarray(cv2.filter2D(np.array(self.original_pil), -1, np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))), "CV2 Sharpen")

    def f_fft(self):
        f = np.fft.fft2(np.array(self.original_pil.convert("L")))
        fshift = np.fft.fftshift(f)
        spec = np.log1p(np.abs(fshift))
        self.apply_filter(Image.fromarray(cv2.normalize(spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)), "FFT Spectrum")

    def _freq_filt(self, type, d0):
        gray = np.array(self.original_pil.convert("L"))
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        r, c = gray.shape
        cr, cc = r//2, c//2
        u, v = np.meshgrid(np.arange(c), np.arange(r))
        dist = np.sqrt((u-cc)**2 + (v-cr)**2)
        if type == 'ilp': mask = (dist <= d0).astype(float)
        elif type == 'ihp': mask = (dist > d0).astype(float)
        elif type == 'glp': mask = np.exp(-(dist**2)/(2*d0**2))
        elif type == 'ghp': mask = 1 - np.exp(-(dist**2)/(2*d0**2))
        res = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
        self.apply_filter(Image.fromarray(cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)), type)

    def f_lpf_ideal(self): self.ask_params("Ideal LPF", [("Cutoff:", 30, 1, 100, False)], lambda v: self._freq_filt('ilp', v[0]))
    def f_lpf_gaussian(self): self.ask_params("Gauss LPF", [("Cutoff:", 30, 1, 100, False)], lambda v: self._freq_filt('glp', v[0]))
    def f_hpf_ideal(self): self.ask_params("Ideal HPF", [("Cutoff:", 30, 1, 100, False)], lambda v: self._freq_filt('ihp', v[0]))
    def f_hpf_gaussian(self): self.ask_params("Gauss HPF", [("Cutoff:", 30, 1, 100, False)], lambda v: self._freq_filt('ghp', v[0]))

    def f_noise_gaussian(self):
        arr = np.array(self.original_pil).astype(float)/255.0
        noisy = np.clip(arr + np.random.normal(0, 0.1, arr.shape), 0, 1)
        self.apply_filter(Image.fromarray((noisy*255).astype(np.uint8)), "Gauss Noise")

    def f_noise_snp(self):
        arr = np.array(self.original_pil)
        noisy = arr.copy()
        prob = 0.05
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                rdn = np.random.rand()
                if rdn < prob/2: noisy[i,j] = 0
                elif rdn > 1-prob/2: noisy[i,j] = 255
        self.apply_filter(Image.fromarray(noisy), "S&P Noise")

    def f_noise_random(self):
        arr = np.array(self.original_pil)
        noise = np.random.randint(-50, 50, arr.shape)
        self.apply_filter(Image.fromarray(np.clip(arr.astype(int)+noise, 0, 255).astype(np.uint8)), "Random Noise")

    def f_compress(self):
        self.ask_params("Compress", [("Scale %:", 50, 1, 100, False)], lambda v: self.apply_filter(self.original_pil.resize((int(self.original_pil.width*v[0]/100), int(self.original_pil.height*v[0]/100)))))

    def f_crop(self):
        w, h = self.original_pil.size
        self.ask_params("Crop", [("Left:", 0, 0, w, False), ("Top:", 0, 0, h, False), ("Width:", w//2, 1, w, False), ("Height:", h//2, 1, h, False)], 
                        lambda v: self.apply_filter(self.original_pil.crop((v[0], v[1], v[0]+v[2], v[1]+v[3]))))

    def f_rgb_channels(self):
        r, g, b = self.original_pil.split()
        self.apply_filter(Image.merge("RGB", (r, g, b)), "RGB")

    def f_cmy(self):
        r, g, b = self.original_pil.split()
        self.apply_filter(Image.merge("RGB", (ImageOps.invert(r), ImageOps.invert(g), ImageOps.invert(b))), "CMY")

    def f_hsv(self): self.apply_filter(Image.fromarray(cv2.cvtColor(np.array(self.original_pil), cv2.COLOR_RGB2HSV)), "HSV")
    
    def f_pseudo_color(self):
        gray = np.array(self.original_pil.convert("L"))
        res = np.zeros((*gray.shape, 3), dtype=np.uint8)
        res[gray < 64] = [255, 0, 0]
        res[(gray >= 64) & (gray < 128)] = [0, 255, 0]
        res[(gray >= 128) & (gray < 192)] = [0, 0, 255]
        res[gray >= 192] = [255, 255, 0]
        self.apply_filter(Image.fromarray(res), "Pseudo Color")

if __name__ == "__main__":
    app = VisionCraftStudio()
    app.mainloop()
