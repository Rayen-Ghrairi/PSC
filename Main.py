from symtable import Class

import numpy as np
import copy
import os
import glymur as gl
from PIL import Image
Image.MAX_IMAGE_PIXELS = None


supported_file_extensions = [".jpg",".png",".tiff",".jp2",".jpx",".jpm",".mj2",".jpf"]
jpeg2000_file_extensions = [".jp2",".jpx",".jpm",".mj2",".jpf"]
supported_file_format = {".jpg":"JPEG",".png":"PNG",".tiff":"TIFF"}
mode='RGB'


class Image_Col:

    def __init__(self,folder_name):
        self.folder=folder_name
        self.ipath_list=[]
        Image_list=os.listdir(folder_name)
        for img in Image_list:
            ipath=os.path.join(self.folder,img)
            if os.path.isfile(ipath):
                _,img_extention=os.path.splitext(ipath)
                if img_extention in supported_file_extensions:
                     self.ipath_list.append(ipath)
        print(self.ipath_list)
    def convert_to_numpy(self,index):
        _,img_extention=os.path.splitext(self.ipath_list[index])
        if img_extention in jpeg2000_file_extensions:
            jp2k=gl.Jp2k(self.ipath_list[index])
            if mode == "RGB":
                image = jp2k[:,:,0:3]
            elif mode == "grayscale":
                image = np.array(Image.fromarray(jp2k[::,::,0:2]).convert('L'))
            else:
                print("ERROR")
                exit(1) 
        else:
            if mode == "RGB":
                image = np.array(Image.open(self.ipath_list[index]).convert("RGB"))
            elif mode == "grayscale":                
                image = np.array(Image.open(self.ipath_list[index]).convert("L"))
            else:
                print("ERROR")
                exit(1)
        return image
    def Patchify(self,index,size,stride):
            image=self.convert_to_numpy(index).copy()
            image_dim=image.shape()
            ipath=self.ipath_list[index]
            image_name=os.path.splitext(os.path.basename(ipath))[0]
            patch_index=[0,0]
            while True:
                patch=image[patch_index[0]*stride:patch_index[0]*stride+size,patch_index[1]*stride:patch_index[1]*stride+size,:]
                patch_image = Image.fromarray(patch)
                patch_name=image_name+"_"+str(patch_index[0])+"_"+str(patch_index[1])+'_'+size+'_'+stride+".png"
                patch_path = os.path.join('data/AF_A20_E_test',patch_name)
                patch_image.save(patch_path)
                if not(patch_index[0]*stride+size<image_dim[0]):
                    patch_index[0]+=1
                elif not(patch_index[1]*stride+size>image_dim[1]):
                    break
                else:
                    patch_index[0]+=1
class
Test=Image_Col('data/AF_A20_E')
print(Test.convert_to_numpy(0))