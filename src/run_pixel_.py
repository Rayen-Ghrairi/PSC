from old_code_cleaned import ImagePool , ImageProcessor
from evaluation import match_predictions_to_gt , precision_recall_from_tp , Pred , load_gt
def eval(folder_path , threshold) :
    options = {}
    options["files"]={}
    options["files"]["output"] ="data/extracts"
    options["files"]["mode"] = "RGB"
    options["files"]["input"] = "data/raw_dataset/AF_A20_E"
    options["cropping"] = {}
    options["cropping"]["enabled"] = False
    options ["destripping"] = {}
    options["destripping"]["enabled"] = False
    options["coregistration"] = {}
    options["coregistration"]["enabled"] = False
    options["coregistration"]["kernel size"] = 50
    options["coregistration"]["samples"] = 20
    options["adaptative binarization"] = {}
    '''options["adaptative binarization"]["enabled"] = True
    options["adaptative binarization"]["minimum brightness"] = 5
    options["adaptative binarization"]["maximum brightness"] = 20
    options["adaptative binarization"]["dark threshold"] = 50
    options["adaptative binarization"]["bright threshold"] = 120
    options["adaptative binarization"]["max value threshold"] = 255
    options["adaptative binarization"]["kernel size"] = 201
    options["adaptative binarization"]["mode"] = "mean" ''' 
    options["adaptative binarization"]["enabled"] = False
    options["adaptative binarization"]["max value threshold"] = 255
    options["adaptative binarization"]["mode"] = "mean"
    options["adaptative binarization"]["minimum brightness"] = threshold
    options["adaptative binarization"]["mode"]
    options["detection crops"] = {}
    options["detection crops"]["background"] = "full"
    options["saved images"] = {}
    options["saved images"]["format"] = ".jpg"
    options["summary view"] = {}
    options["summary view"]["enabled"] = False
    options["summary view"]["color"] = "fuchsia"
    options["summary view"]["line width"] = 10
    options['labeling'] = {}
    options["labeling"]["detection width"] = 70
    processor = ImageProcessor(options)
    preds = []
    coords_dico = processor.run()
    for key in coords_dico.keys():
        for coord in coords_dico[key]:
            preds.append(Pred(image=key,bbox =coord ))
    gt_map_full = load_gt()
    eval_images = ["AF_A20_E_2024-04-02_06H01M.jp2",]
    gt_map = {img: gt_map_full.get(img, []) for img in eval_images}
    tp_flags , total_gt = match_predictions_to_gt(preds, gt_map , mode = "iou" , iou_thresh= 0.15)
    print(tp_flags , total_gt)
    precision , recall = precision_recall_from_tp(tp_flags , total_gt)
    print(precision , recall)
    for k in range(len(tp_flags)) :
        if tp_flags[k]:
            print(preds[k].bbox)
    return
eval("data/raw_dataset/AF_A20_E" ,30)