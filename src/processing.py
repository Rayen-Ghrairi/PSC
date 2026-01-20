import numpy 
import random
from skimage.filters.rank import mean as skimage_mean
from skimage.measure import label, find_contours, regionprops
from skimage.registration import optical_flow_ilk
from skimage.transform import warp
from skimage.filters import threshold_otsu
from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw 
from typing import List, Tuple
import cv2 as cv



class Processor:
    """Gère le découpage d'images en patchs."""
    
    def __init__(self, patch_size=224, stride=112 , subpatch_size = 224 , options =None):
        self.patch_size = patch_size
        self.subpatch_size = subpatch_size
        self.stride = stride
        self.options = options

    def patchify(self, image):
        """
        Découpe une image numpy en patchs.
        Retourne: liste des patchs, liste des coordonnées (y, x)
        """
        h, w = image.shape[:2]
        patches = []
        coords = []
        
        # Vérification de sécurité
        if h < self.patch_size or w < self.patch_size:
            raise ValueError(f"L'image ({h}x{w}) est plus petite que la taille du patch ({self.patch_size})")

        for i in range(0, h - self.patch_size + 1, self.stride):
            for j in range(0, w - self.patch_size + 1, self.stride):
                patch = image[i : i + self.patch_size, j : j + self.patch_size]
                patches.append(patch)
                coords.append((i, j))
                
        return patches, coords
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



    def coregistration(self, img1:numpy.ndarray, img2:numpy.ndarray, kernel_size:int, n=10) -> numpy.ndarray:
        """Coregistration based on optical flow computed over sub samples.
        ##aligns the two images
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

    def binarization(self, img:numpy.ndarray, threshold : float=0.0 ,mode = None , k = 100 ,background_suppression = None, 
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
        MIN_VALUE = 1000
        MAX_VALUE = 10000000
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
   