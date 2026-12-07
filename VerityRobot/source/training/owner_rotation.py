"""Quarter-turn training transform for labelled detection boxes in normalized coordinates."""
import random
import numpy as np

class QuarterTurn:
    def __call__(self, sample):
        turns=random.randrange(4)
        if not turns:return sample
        instances=sample["instances"]
        if not instances.normalized or len(instances.segments) or instances.keypoints is not None:
            raise ValueError("QuarterTurn requires normalized detection boxes")
        instances.convert_bbox("xywh")
        boxes=instances.bboxes.copy()
        x,y,w,h=boxes.T.copy()
        if turns==1: boxes[:]=np.stack((y,1-x,h,w),axis=1)
        elif turns==2: boxes[:]=np.stack((1-x,1-y,w,h),axis=1)
        else: boxes[:]=np.stack((1-y,x,h,w),axis=1)
        instances.update(boxes)
        sample["img"]=np.ascontiguousarray(np.rot90(sample["img"],turns))
        sample["resized_shape"]=sample["img"].shape[:2]
        return sample

