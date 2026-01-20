from src.dataloader import InvertebrateDataset
from src.model import FeatureExtractor , SimilarityCalculator
from src.processing import Processor
import os
import json

def run(folder : str , pysoiloptions : dict , model_name):
    dataset = InvertebrateDataset(folder_path= folder , mode= 'RGB')
    extractor = FeatureExtractor(model_name=model_name )
    processor = Processor(patch_size = 224 , stride = 112 , options = pysoiloptions)
    substractor = SimilarityCalculator()
    extracted_coords = {}
    if not os.path.isdir(processor.options["files"]["output"]):
        os.mkdir(processor.options["files"]["output"])

    outdirpath = os.path.join(processor.options["files"]["output"],"extract")
    
    if not os.path.isdir(outdirpath):
        os.mkdir(outdirpath)
    with open(os.path.join(processor.options["files"]["output"],"options.json"), "w") as fhandler:
        json.dump(processor.options, fhandler, sort_keys=False, indent=4)
    ## A changer si les images ne sont pas toutes successives.
    pairs_count  = len(dataset) - 1
    remaining_pairs_count = len(dataset) - 1
    while remaining_pairs_count > 0:            
        img1 = dataset[pairs_count - remaining_pairs_count]
        img2 = dataset[pairs_count - remaining_pairs_count + 1]
        remaining_pairs_count -= 1
    
        if processor.options["cropping"]["enabled"]:
            values = [
                processor.options["cropping"]["manual r0"],
                processor.options["cropping"]["manual r1"],
                processor.options["cropping"]["manual c0"],
                processor.options["cropping"]["manual c1"]
                ]
    
            bbox, img1 = processor.crop(img1, mode=processor.options["cropping"]["mode"], values=values, sample_width=processor.options["cropping"]["sample width"])
            _, img2 = processor.crop(img2, mode="manual", values=bbox, sample_width=None)                

        '''if processor.options["destripping"]["enabled"]:                
            img2 = processor.destripping(img1, img2, exclude_width=processor.options["destripping"]["exclusion width"]) '''               

        if processor.options["coregistration"]["enabled"]:
            img2 = processor.coregistration(img1, img2, processor.options["coregistration"]["kernel size"], n=processor.options["coregistration"]["samples"])                
        patches_1 = processor.patchify(image = img1)
        patches_2 = processor.patchify(image = img2)
        features_1 = extractor.extract_patches_features(patches_1)
        features_2 =  extractor.extract_patches_features(patches_2)
        difference = substractor.compute_difference_map(features_1 , features_2)
        

                       
        binary_mask = processor.binarization(difference , 
                                                background_suppression=processor.options["adaptative binarization"]["background_suppression"],
                                                kernel_size= processor.options["adaptative binarization"]["kernel_size"],
                                                sigmax = processor.options["adaptative binarization"]["sigmax"],
                                                mode = processor.options["adaptative binarization"]["mode"],
                                                k = processor.options["adaptative binarization"]["k"],
                                                threshold= processor.options["adaptative binarization"]["threshold"]
                                                 )


        #memory issue here
        labeled_img = processor.get_labeled_image(binary_mask, bboxes_width=processor.options["labeling"]["detection width"])                                    
        #long and monothreaded
        polygon_list = processor.find_detection_polygons(labeled_img)            
        extracted_coords[dataset.image_paths[pairs_count - remaining_pairs_count]] = []
        for index in range(len(polygon_list)):
            ### MIGHT CRASH SOMEWHERE HERE                
            crop, bbox = processor.get_detection_crop(img2, labeled_img, index+1, background=processor.options["detection crops"]["background"])
            fname = dataset.image_paths[pairs_count - remaining_pairs_count]
            fname, _ = os.path.splitext(fname)
            fname += "_" + str(bbox[1]) + "_" + str(bbox[0]) + "_" + str(bbox[3]) + "_" + str(bbox[2])        
            extracted_coords[dataset.image_paths[pairs_count - remaining_pairs_count]].append([bbox[1] , bbox[0],bbox[3],bbox[2] , pairs_count - remaining_pairs_count])
            fname = os.path.join(outdirpath,fname)                
            processor.pool.write(crop, fname, fileformat=processor.options["saved images"]["format"])
            #might remove crop from memory            
        
        if processor.options["summary view"]["enabled"]:
            polygon_preview = processor.draw_preview(img2, polygon_list, color=processor.options["summary view"]["color"], width=processor.options["summary view"]["line width"])
            dataset.image_paths[pairs_count - remaining_pairs_count]
            fname, _ = os.path.splitext(fname)
            fname = os.path.join(processor.options["files"]["output"],fname + "_preview")
            processor.pool.write(polygon_preview, fname, fileformat='.png')                
    return extracted_coords 
