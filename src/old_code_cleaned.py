import argparse
import json
import math
import os
import random
import sys
from typing import List, Tuple
import cv2 as cv
import glymur
import numpy

from skimage.registration import optical_flow_ilk
from skimage.transform import warp
from skimage.filters import threshold_otsu
from skimage.filters.rank import mean as skimage_mean
from skimage.measure import label, find_contours, regionprops

from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw 

Image.MAX_IMAGE_PIXELS = None


class ImagePool:
    """This class handle the image dataset. Use it to load all images found in a folder, and then call each sample with `next` method.
    The files found are alphabetically sorted, and discarded if their extension is not found among the supported list
    Supported file extensions: '.jpg','.png','.tiff','.jp2','.jpx','.jpm','.mj2','.jpf'  
    """
    supported_file_extensions = [".jpg",".png",".tiff",".jp2",".jpx",".jpm",".mj2",".jpf"]
    jpeg2000_file_extensions = [".jp2",".jpx",".jpm",".mj2",".jpf"]
    supported_file_format = {".jpg":"JPEG",".png":"PNG",".tiff":"TIFF"}

    def __init__(self, folder:str):
        self.fpath_list = list()

        items_found = os.listdir(folder)

        for item in items_found:
            fpath = os.path.join(folder, item)
            if os.path.isfile(fpath):
                _, file_extension = os.path.splitext(fpath)
                if file_extension in self.supported_file_extensions:                    
                    self.fpath_list.append(fpath)

        if len(self.fpath_list) < 2:            
            print("ERROR: ONLY 1 FILE FOUND")
            print("ERROR: NEEDS AT LEAST TWO FILES")
            exit(1)

        self.pairs_count = len(self.fpath_list)-1
        self.remaining_pairs_count = self.pairs_count
        self.fpath_list.sort(reverse=True)
        self.img1 = None
        self.img2 = None

        return None
    
    def next(self):
        """Iterates to the next pair.

        Returns:
            (str, str): Paths of the next pair of images
        """
        ##must check stuff
        #first pass might be None None
        if self.img1 is None and self.img2 is None:
            self.img1 = self.fpath_list.pop()
            self.img2 = self.fpath_list.pop()
        else:
            self.img1 = self.img2
            self.img2 = self.fpath_list.pop()

        self.remaining_pairs_count -= 1
        return (self.img1, self.img2)

    
    def get(self, idx:int, mode:str="RGB") -> numpy.ndarray:
        """Get an image in the current pair as a numpy.array

        Args:
            idx (int): Index of the image. `0` for the first item,  `1` for the second item.
            mode (str, optional): Read image as grayscale or RGB. Defaults to "RGB".

        Returns:
            numpy.ndarray: The matrix representation of the image
        """

        if  idx==0:            
            img = self.read(self.img1, mode=mode)
        elif idx==1:
            img = self.read(self.img2, mode=mode)

        else:
            print("ERROR: indices must be 0 or1")
            exit(1)
        return img
    
    def get_fname(self, idx:int) -> str:
        """Get the file path of an item in the current pair.

        Args:
            idx (int): Index of the image. `0` for the first item,  `1` for the second item.

        Returns:
            str: The absolute filepath
        """
        if  idx==0:
            fpath = os.path.basename(self.img1)
        elif idx==1:
            fpath = os.path.basename(self.img2)

        else:
            print("ERROR: indices must be 0 or1")
            exit(1)
        return fpath


    def read(self, fpath:str, mode="RGB") -> numpy.ndarray:
        """Read the image found at the specified filepath
        Handles JPEG2000.

        Args:
            fpath (str): Absolute path to the target file
            mode (str, optional): Read image as grayscale or RGB. Defaults to "RGB".

        Returns:
            numpy.ndarray: The matrix representation of the image
        """
        _, file_extension = os.path.splitext(fpath)
        if file_extension in self.jpeg2000_file_extensions:
            j2khandler = glymur.Jp2k(fpath)
            if mode == "RGB":
                image = j2khandler[::,::,0:3]                
            elif mode == "grayscale":
                image = numpy.array(Image.fromarray(j2khandler[::,::,0:2]).convert('L'))
            else:
                print("ERROR: unsupported mode ({})".format(mode))
                print("ERROR: Only 'RGB' and 'grayscale' are supported")
                exit(1)


        else:
            if mode == "RGB":
                image = numpy.array(Image.open(fpath).convert("RGB"))

            elif mode == "grayscale":                
                image = numpy.array(Image.open(fpath).convert("L"))

            else:
                print("ERROR: unsupported mode ({})".format(mode))
                print("ERROR: Only 'RGB' and 'grayscale' are supported")
                exit(1)

        return image
    
    def write(self, image:numpy.ndarray, fpath:str, fileformat:str=None, scale=1.0, **kwargs):
        """Write a numpy matrix representation of an image at the specified path.

        Args:
            image (numpy.ndarray): Matrix representation of the image.
            fpath (str): Destination path.
            fileformat (str, optional): Extension of the image (no actual image format). Available options are ".jpg",".png",".tiff",".jp2",".jpx",".jpm",".mj2",".jpf". Defaults to None.
            scale (float, optional): Scaling factor. use value <1.0 to decrease image size. Defaults to 1.0.
        """

        if fileformat is None:
            filename, fileformat = os.path.splitext(fpath)
        else:
            filename, _ = os.path.splitext(fpath)
    
        if fileformat not in self.supported_file_extensions:
            print("ERROR unspported file extension")
            exit(1)
        
        if scale != 1.0:
            h,w,*_ = image.shape
            h = round(h*scale)
            w = round(w*scale)
            image = numpy.array(Image.fromarray(image.astype('uint8')).resize((w, h)))

        if fileformat in self.jpeg2000_file_extensions:
            if image.ndim!=3:
                print("ERROR, JPEG2000 file format does not support grayscale images")
                exit(1)
            path = filename + fileformat
            #NOTIFY print("save it as jpeg at ", path)
            j2ksavehandler = glymur.Jp2k(path)            
            j2ksavehandler[:] = image.astype('uint8')            

        else:
            path = filename + fileformat            
            #NOTIFY print("save it as jpeg at ", path)
            image = Image.fromarray(image.astype('uint8'))
            image.save(path,self.supported_file_format[fileformat], **kwargs)

            return None





class ImageProcessor:
    """This class provides an interface to the whole image processing chain.

    """
    
    palette ={
        'white':(255, 255, 255),
        'silver': (192, 192, 192),
        'gray': (128, 128, 128),
        'black': (0, 0, 0),
        'red': (255, 0, 0),
        'maroon': (128, 0, 0),
        'yellow': (255, 255, 0),
        'olive': (128, 128, 0),
        'lime': (0, 255, 0),
        'green': (0, 128, 0),
        'aqua': (0, 255, 255),
        'teal': (0, 128, 128),
        'blue': (0, 0, 255),
        'navy': (0, 0, 128),
        'fuchsia': (255, 0, 255),
        'purple': (128, 0, 128)
        }


    def __init__(self,  pysoilprocessoroptions: dict):
        self.options = pysoilprocessoroptions
        self.pool = ImagePool(self.options["files"]["input"])
        self.total_steps = self._compute_steps()
        return None


    def _compute_steps(self):
        """Update the number of steps according to the options

        Returns:
            int: total number of steps
        """
        nsteps = 4
        + self.options["cropping"]["enabled"]
        + self.options["destripping"]["enabled"]
        + self.options["coregistration"]["enabled"]
        + self.options["adaptative binarization"]["enabled"]
        + self.options["summary view"]["enabled"]
        
        return self.pool.pairs_count * nsteps


    def run(self):
        """Main interface for the image processing chain.
        """
        extracted_coords = {}
        if not os.path.isdir(self.options["files"]["output"]):
            os.mkdir(self.options["files"]["output"])

        outdirpath = os.path.join(self.options["files"]["output"],"extract")
        
        if not os.path.isdir(outdirpath):
            os.mkdir(outdirpath)
        with open(os.path.join(self.options["files"]["output"],"options.json"), "w") as fhandler:
            json.dump(self.options, fhandler, sort_keys=False, indent=4)
        
        
        while self.pool.remaining_pairs_count > 0:            
            self.pool.next()
            img1 = self.pool.get(0,mode=self.options["files"]["mode"])
            img2 = self.pool.get(1,mode=self.options["files"]["mode"])
            
            if self.options["cropping"]["enabled"]:
                values = [
                    self.options["cropping"]["manual r0"],
                    self.options["cropping"]["manual r1"],
                    self.options["cropping"]["manual c0"],
                    self.options["cropping"]["manual c1"]
                    ]
        
                bbox, img1 = self.crop(img1, mode=self.options["cropping"]["mode"], values=values, sample_width=self.options["cropping"]["sample width"])
                _, img2 = self.crop(img2, mode="manual", values=bbox, sample_width=None)                

            if self.options["destripping"]["enabled"]:                
                img2 = self.destripping(img1, img2, exclude_width=self.options["destripping"]["exclusion width"])                

            if self.options["coregistration"]["enabled"]:
                img2 = self.coregistration(img1, img2, self.options["coregistration"]["kernel size"], n=self.options["coregistration"]["samples"])                

            difference = self.image_positive_difference(img1,img2)
            
            if self.options["adaptative binarization"]["enabled"]:
                thresholds_values = [
                    self.options["adaptative binarization"]["minimum brightness"],
                    self.options["adaptative binarization"]["maximum brightness"],
                    self.options["adaptative binarization"]["dark threshold"],
                    self.options["adaptative binarization"]["bright threshold"],
                    self.options["adaptative binarization"]["max value threshold"]
                    ]                
                binary_mask = self.adaptative_binarization(img1,difference,kernel_size=self.options["adaptative binarization"]["kernel size"], adaptative_thresholds=thresholds_values, mode=self.options["adaptative binarization"]["mode"])

            else:
                max_threshold = self.options["adaptative binarization"]["max value threshold"]
                min_threshold = self.options["adaptative binarization"]["minimum brightness"]

                binary_mask = self.binarization(difference, min_threshold, max_threshold, mode=self.options["adaptative binarization"]["mode"])
            #memory issue here
            labeled_img = self.get_labeled_image(binary_mask, bboxes_width=self.options["labeling"]["detection width"])                                    
            #long and monothreaded
            polygon_list = self.find_detection_polygons(labeled_img)            
            extracted_coords[self.pool.get_fname(1)] = []
            print(len(polygon_list))
            for index in range(len(polygon_list)):
                ### MIGHT CRASH SOMEWHERE HERE                
                crop, bbox = self.get_detection_crop(img2, labeled_img, index+1, background=self.options["detection crops"]["background"])
                fname = self.pool.get_fname(1)
                fname, _ = os.path.splitext(fname)
                H,W = labeled_img.shape
                fname += "_" + str(bbox[1]) + "_" + str(H-bbox[0]) + "_" + str(bbox[3]) + "_" + str(H-bbox[2])        ##added H- because of the error in gts
                extracted_coords[self.pool.get_fname(1)].append((bbox[1] , H-bbox[2], bbox[3], H-bbox[0]))
                fname = os.path.join(outdirpath,fname)                
                self.pool.write(crop, fname, fileformat=self.options["saved images"]["format"])
                #might remove crop from memory            
            
            if self.options["summary view"]["enabled"]:
                polygon_preview = self.draw_preview(img2, polygon_list, color=self.options["summary view"]["color"], width=self.options["summary view"]["line width"])
                fname = self.pool.get_fname(1)
                fname, _ = os.path.splitext(fname)
                fname = os.path.join(self.options["files"]["output"],fname + "_preview")
                self.pool.write(polygon_preview, fname, fileformat='.png')                
        return extracted_coords 
    ##extracted_coords contient les coordonnées des boîtes extraites de la forme dict [img_path,list((min_col, min_row, max_col, max_row))]


    def crop(self, img:numpy.ndarray, values:List[int]=None, mode:str="auto", sample_width:int=50) -> Tuple[Tuple[int,int,int,int], numpy.ndarray]:        
        """Crop an image, automatically or manually.

        Args:
            img (numpy.ndarray): Matrix representation of the image.
            values (List[int], optional): User provided [rmin, rmax, cmin, cmax]. Defaults to None.
            mode (str, optional): Cropping mode. Choose between "auto" or "manual" . Defaults to "auto".
            sample_width (int, optional): Width of the sampling band used for automatic cropping. Defaults to 50.

        Returns:
            Tuple[Tuple[int,int,int,int], numpy.ndarray]: Crop position and Matrix representation of the cropped image.            
        """


        if mode == "auto":
            grayscale = numpy.array(Image.fromarray(img).convert('L'))
            rmin, rmax, cmin, cmax = self._autocropping(grayscale, sample_width)
            
        else:
            if values is None:
                print("Error, must provide values")
                exit(1)
            rmin, rmax, cmin, cmax = values

        return (rmin, rmax, cmin, cmax), img[rmin:rmax,cmin:cmax,:]
    

    def _autocropping(self, grayscale_img:numpy.ndarray, sample_width: int) -> Tuple[int]:
        """Otsu Thresholding based cropping.
        Assess the position of a bright band on the exterior border of the image by using Otsu thresholding.
        Use a band of size `sample_width` to estimate the cropping rectangle position.
        Works only on grayscale images.

        Args:
            grayscale_img (numpy.ndarray): Matrix representation of the grayscale image.
            sample_width (int): Width of the sampled horizontal and vertical bands.

        Returns:
            Tuple[int]: rmin, rmax, cmin, cmax values
        """
        h,w = grayscale_img.shape

        test_row_min = max(0,(h - sample_width)//2)
        test_row_max = min(h,(h + sample_width)//2)
        test_col_min = max(0,(w - sample_width)//2)
        test_col_max = min(w,(w + sample_width)//2)

        sub_image = grayscale_img[:,test_col_min:test_col_max]
        threshold = threshold_otsu(sub_image)
        sub_binary = sub_image >= threshold
        
        bool_col = numpy.invert(numpy.sum(sub_binary,axis=1, dtype='bool'))
        
        rmin = next((i for i, x in enumerate(bool_col) if x), 0)
        rmax = h-next((i for i, x in enumerate(bool_col[::-1]) if x), 0)

        sub_image = grayscale_img[test_row_min:test_row_max,:]
        threshold = threshold_otsu(sub_image)
        
        sub_binary = sub_image >= threshold
        
        bool_col = numpy.invert(numpy.sum(sub_binary, axis=0, dtype='bool'))
        
        cmin = next((i for i, x in enumerate(bool_col) if x), 0)
        cmax = w - next((i for i, x in enumerate(bool_col[::-1]) if x), 0)

        return rmin, rmax, cmin, cmax


    def destripping(self, img1:numpy.ndarray, img2:numpy.ndarray, exclude_width:int=0) -> numpy.ndarray:
        """Simple destripping algorithm base on mean and variance of a selected column of pixels.

        Args:
            img1 (numpy.ndarray): Reference image.
            img2 (numpy.ndarray): Provided image to fix.
            exclude_width (int, optional): Exclude a part of the top and bottom of the image. Defaults to 0.

        Returns:
            numpy.ndarray: Matrix representation of the destripped image
        """
        h, w, *_ = img1.shape

        img1_mean_col_values = numpy.mean(img1,0,keepdims=True).clip(0, 255).astype(numpy.uint8)
        img1_mean_std_values = numpy.std(img1,0,keepdims=True)#.clip(0, 255).astype(numpy.uint8)
        if exclude_width > 0:
            img2_mean_col_values = numpy.mean(img2[exclude_width:-exclude_width,:],0,keepdims=True).clip(0, 255).astype(numpy.uint8)
            img2_mean_std_values = numpy.std(img2[exclude_width:-exclude_width,:],0,keepdims=True)#.clip(0, 255).astype(numpy.uint8)
        else:
            img2_mean_col_values = numpy.mean(img2,0,keepdims=True).clip(0, 255).astype(numpy.uint8)
            img2_mean_std_values = numpy.std(img2,0,keepdims=True)#.clip(0, 255).astype(numpy.uint8)

        gain = (img1_mean_std_values / img2_mean_std_values)#.clip(0, 255).astype(numpy.uint8)
        offset = (img1_mean_col_values - gain * img2_mean_col_values)#.clip(0, 255).astype(numpy.uint8)
        corrected_image2 = (img2 * numpy.repeat(gain, h, axis=0) + numpy.repeat(offset, h, axis=0))#.clip(0, 255).astype(numpy.uint8)

        return corrected_image2.clip(0, 255).astype(numpy.uint8)

    
    def coregistration(self, img1:numpy.ndarray, img2:numpy.ndarray, kernel_size:int, n=10) -> numpy.ndarray:
        """Coregistration based on optical flow computed over sub samples.

        Args:
            img1 (numpy.ndarray): Matrix reprensentation of the reference image.
            img2 (numpy.ndarray): Matrix reprensentation of the image to fix.
            kernel_size (int): Size of the sample used for optical flow computation.
            n (int, optional): Number of samples. Defaults to 10.

        Returns:
            numpy.ndarray: Matrix representation of the registered image.
        """
        h,w,*_ = img1.shape
        k = int(kernel_size)
        
        vlist = list()
        ulist = list()
        for i in range(n):        
            hmin = random.randint(0,h-k)
            wmin = random.randint(0,w-k)
            
            sub_img1 = numpy.array(Image.fromarray(img1[hmin:hmin+k, wmin:wmin+k,:]).convert('L'))
            sub_img2 = numpy.array(Image.fromarray(img2[hmin:hmin+k, wmin:wmin+k,:]).convert('L'))
            
            v, u = optical_flow_ilk(sub_img1, sub_img2, radius=1000)
            vlist.append(numpy.mean(v))
            ulist.append(numpy.mean(u))
       
        #warp by hand, just append where missing values
        corrected_image2 = self._warp(img2, int(numpy.mean(ulist)), int(numpy.mean(vlist)))

        return corrected_image2.astype('uint8')

    def _warp(self, img:numpy.ndarray, delta_row:int, delta_col:int) -> numpy.ndarray:
        """Warp a matrix by mirroring values.

        Args:
            img (numpy.ndarray): A matrix of dimensions >= 2.
            delta_row (int): Translation value in the row direction.
            delta_col (int): Translation value in the column direction.

        Returns:
            numpy.ndarray: The warped matrix
        """
        warped_image = numpy.roll(img, -delta_row, axis=1)
        warped_image = numpy.roll(warped_image, -delta_col, axis=0)
        return warped_image


    def image_positive_difference(self, img1:numpy.ndarray, img2:numpy.ndarray) -> numpy.ndarray:
        """Difference between two images, clipping it to positive values.
        Supports grayscale and color images

        Args:
            img1 (numpy.ndarray): Matrix representation of the first image.
            img2 (numpy.ndarray): Matrix representation of the second image.

        Returns:
            numpy.ndarray: Matrix representation of the difference.
        """
        #warnng, numpy performs a wrapping when values are outside 0-255
        return numpy.abs(img2.astype(numpy.int16) - img1.astype(numpy.int16)).clip(0, 255).astype(numpy.uint8)
####i changed sthg here it was return numpy.subtract(img2.astype(numpy.int16), img1).clip(0, 255).astype(numpy.uint8)    
        

    def binarization(self, img:numpy.ndarray, min_value:int, max_value:int, mode="grayscale") -> numpy.ndarray:
        """Simple binarization using two constant thresholds.

        Args:
            img (numpy.ndarray): Matrix representation of the image.
            min_value (int): Minimum value.
            max_value (int): Maximum value.

        Returns:
            numpy.ndarray: Matrix representation of the binarized image.
        """
        if mode not in ["grayscale", "mean"]:
            print("ERROR, adaptative binarizaion mode must be 'mean' or 'grayscale'")
        else:
            if mode=="grayscale":
                img = numpy.array(Image.fromarray(img).convert('L'))                

            if mode=="mean":
                img = numpy.mean(img, axis=2).astype('uint8')
                                
        binary_image = (img > min_value) & (img < max_value)        
        return binary_image
    

    def adaptative_binarization(self, base_img:numpy.ndarray, diff_img:numpy.ndarray, max_value:int=255, adaptative_thresholds:List[int]=[5,20,50,120,255], kernel_size=201, mode="grayscale") -> numpy.ndarray:
        """Binarization based on local grayscale value.
        The algorithm tends to reduce the threshold for bright areas

        Args:
            base_img (numpy.ndarray): Original image.
            diff_img (numpy.ndarray): Difference between two images.
            max_value (int, optional): _description_. Defaults to 255.
            adaptative_thresholds (List[int], optional): _description_. Defaults to [5,20,50,120,255].
            kernel_size (int, optional): _description_. Defaults to 201.
            mode (str, optional): _description_. Defaults to "grayscale".

        Returns:
            numpy.ndarray: Matrix representation of the binarized image.
        """
        
        if mode not in ["grayscale", "mean"]:
            print("ERROR, adaptative binarizaion mode must be 'mean' or 'grayscale'")
        else:
            if mode=="grayscale":
                base_img = numpy.array(Image.fromarray(base_img).convert('L'))
                diff_img = numpy.array(Image.fromarray(diff_img).convert('L'))

            if mode=="mean":
                base_img = numpy.mean(base_img, axis=2).astype('uint8')
                diff_img = numpy.mean(diff_img, axis=2).astype('uint8')

        minimum_bright_value, maximum_bright_value, dark_threshold, bright_threshold, threshold_max = adaptative_thresholds
        weight = ((minimum_bright_value-maximum_bright_value)/(bright_threshold-dark_threshold))
        bias = maximum_bright_value - weight*dark_threshold        
        footprint = numpy.ones((kernel_size,kernel_size))

        threshmap = skimage_mean(base_img,footprint)#long and monothreaded

        threshmap = (threshmap*weight + bias).astype("int16")                
        threshmap[threshmap < minimum_bright_value] = minimum_bright_value
        threshmap[threshmap > maximum_bright_value] = maximum_bright_value        
        binary_mask = ((diff_img > threshmap) & (diff_img < threshold_max))
        
        #might ADD warning if minimum difference is too low

        return binary_mask*255

    def binarization_2(self, img:numpy.ndarray, threshold : float=0.0 ,mode = None , k = 100 ,background_suppression = None, 
                                kernel_size = 1600 , sigmax : float=0.0) -> numpy.ndarray:
            if background_suppression == "Gaussian":
                ksize = (kernel_size//self.subpatch_size)|1
                fond = cv.GaussianBlur(img ,ksize = (ksize , ksize) , sigmaX= 8 )
                img = img - fond

            elif background_suppression == "mean":
                fond = cv.blur(img ,(kernel_size//self.subpatch_size ,kernel_size//self.subpatch_size ))
                img = img - fond
        
            if mode=="simple":
                return(img>threshold)
            elif mode =="top":
                rix = - numpy.partition((numpy.flatten(-img)), k)[k-1]
                return(img>=rix)






    def get_labeled_image(self, binary_img:numpy.ndarray, bboxes_width:int=70) -> numpy.ndarray:
        """Set labels to a binary image, returning large blocks.
        Increase the bounding box width of `bboxes_width` argument

        Args:
            binary_img (numpy.ndarray): The binary image.
            bboxes_width (int, optional): Additionnal width applied to bounding boxes. Defaults to 70.

        Returns:
            numpy.ndarray: The labeled image.
        """
        MIN_VALUE = 400 ###fix it
        MAX_VALUE = 1000000###fix it
        h,w = binary_img.shape
        labeled_img = label(binary_img)
        regionprops_list = regionprops(labeled_img)
        larger_bboxes_mask_img = numpy.zeros(binary_img.shape).astype('bool')
        for regionprops_value in regionprops_list:
            if regionprops_value.area> MIN_VALUE and regionprops_value.area<MAX_VALUE:            
                larger_bboxes_mask_img = self._draw_larger_bboxes(larger_bboxes_mask_img, regionprops_value.bbox, bboxes_width)            
        labeled_img = label(larger_bboxes_mask_img)
        return labeled_img


    def find_detection_polygons(self, labeled_img:numpy.ndarray) -> List[List[numpy.ndarray]]:
        """Get the polygon contour of each labeled object.

        Args:
            labeled_img (numpy.ndarray): A labeled image.

        Returns:
            List[List[numpy.ndarray]]: List of contour positions
        """        
        regionprops_list = regionprops(labeled_img)
        contourlist = list()
        #might multithread this part
        
        for regionprops_value in regionprops_list:
            contour = find_contours(labeled_img==regionprops_value.label)
            contourlist.append(contour)
        return contourlist
    

    def _draw_larger_bboxes(self, binary_img:numpy.ndarray, bbox_coordinates: Tuple[int], width: int) -> numpy.ndarray:
        """Draw a bounding box of a given width on a binary image.

        Args:
            binary_img (numpy.ndarray): A binary image.
            bbox_coordinates (Tuple): r0,c0,r1,c1 coordinates of the bounding box.
            width (int): Width of the bounding box.

        Returns:
            numpy.ndarray: The binary image with large bounding boxes
        """
        h,w = binary_img.shape
        min_row, min_col, max_row, max_col = bbox_coordinates
        min_row = max(0,min_row-width)
        min_col = max(0,min_col-width)
        max_row = min(h, max_row+width)
        max_col = min(w, max_col+width)
        binary_img[min_row:max_row,min_col:max_col] = True
        return binary_img

    
    def get_detection_crop(self, original_image:numpy.ndarray, labeled_img: numpy.ndarray, index:int, background="full") -> Tuple[numpy.ndarray, Tuple[int, int, int ,int]]:
        """Crop an image according to a labeled image.

        Args:
            original_image (numpy.ndarray): The original image.
            labeled_img (numpy.ndarray): A labeled image.
            index (int): Index value of the cropped label.
            background (str, optional): ype of cropping. Choose "full" for keeping the background, "black" for setting it to zero and "transparent" for adding transparency. Defaults to "full".

        Returns:
            Tuple[numpy.ndarray, Tuple[int, int, int ,int]]: The cropped image and its bounding box.
        """

        if background not in ["full", "black", "transparent"]:
            print("ERROR, 'background value must be in 'full', 'black', 'transparent'")
            exit(1)

        labeled_img = (labeled_img==index)*1
        props = regionprops(labeled_img)
        bbox = props[0].bbox
        min_row, min_col, max_row, max_col = bbox
        
        labeled_img = numpy.repeat(labeled_img[:, :, numpy.newaxis], original_image.ndim , axis=2)
        
        if background=="full": 
            crop = original_image[min_row:max_row, min_col:max_col]

        if background=="black":
            original_image = original_image * labeled_img
            crop = original_image[min_row:max_row, min_col:max_col]

        if background=="transparent":
            original_image = original_image * labeled_img
            crop = original_image[min_row:max_row, min_col:max_col,:]
            alpha_mask = labeled_img[min_row:max_row, min_col:max_col,0:1]*255

            crop = numpy.concatenate((crop, alpha_mask), axis=2)

        return crop, bbox

   
    def draw_preview(self, original_image: numpy.ndarray, polygons:List[numpy.ndarray], color="fuchsia", width=10, fontsize=50) -> numpy.ndarray:
        """Return an image with labels and contours overlayed.

        Args:
            original_image (numpy.ndarray): The original image.
            polygons (List[numpy.ndarray]): List of the bounding contours.
            color (str, optional): Rendering color of the bounding contours and its digit label. Defaults to "fuchsia".
            width (int, optional): Width of the contour. Defaults to 10.
            fontsize (int, optional): Size of the font used for the digit label. Defaults to 50.

        Returns:
            numpy.ndarray: The original image with contours.
        """
        h,w, *_ = original_image.shape
        font = ImageFont.load_default(fontsize)
        centroid_list = list()

        for idx in range(len(polygons)):
            polygon = polygons[idx][0] #numpy.array (n,2)
            n_coords, _ = polygon.shape
            for i in range(n_coords) :
                r = polygon[i,0]
                c = polygon[i,1]                
                rstart = max(0,math.floor(r)-width//2)
                rend = min(h,math.ceil(r)+width//2)
                cstart = max(0,math.floor(c)-width//2)
                cend = min(w,math.ceil(c)+width//2)            
                original_image[rstart:rend, cstart:cend,:] = self.palette[color]

            centroid = numpy.mean(polygon,axis=0).astype("int")            
            (fwidth, fbaseline), _ = font.font.getsize(str(idx+1))
            
            centroid = (centroid[1]-fwidth//2, centroid[0]-fbaseline)            
            centroid_list.append(centroid)

        img = Image.fromarray(original_image)
        draw = ImageDraw.Draw(img)
        idx = 0
        for position in centroid_list:
            idx+=1
            draw.text(position,str(idx),self.palette[color],font=font)
        
        return numpy.array(img).astype('uint8')
    