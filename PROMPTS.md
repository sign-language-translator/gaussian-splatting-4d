# Task: 4D Gaussian Splatting from uncalibrated, roughly synchronized few-camera videos

## Chat history with coding agent

### Message 1

i have 2-6 second videos
each scene captured with 4 cameras which are held fixed in tripods
all are different cameras from phones, laptops or hand held cameras
each camera can have a different frame rate e.g. here are the unique fps values from my clips: [25.0, 29.58, 29.92, 29.97, 30.0, 30.01, 30.25, 30.48]. the fps stays constant throughout the clip for each camera
each camera can also have different resolution
one camera is at the front and other 3 will be 45-60 degrees left/right or up/down
the clips are approximately time syncronized. the cameras were roughly syncronized with a light on/off sequence at the start of the recording session, then manually finding those frames in each video and setting time offsets. the clips were extracted from those long recordings and the offsets so the clips now don't contain the light on/off sequence, just the a human performance. and since the offsets were defined manually, the time syncronization between different cameras should be under 3 frames i guess. sometimes the durations might be off by a 100ms or so, so align them in the middle by considering the longest the actual duration and putting half of the duration difference from the longest at the start of the clip.
there are no QR patterns in the scene. e.g. in one of the rooms, theres just a white wall in the background and a carpet on floor with a person doing activities (the pipeline should generalize). the person is always front facing (in other words, there is always a camera directly infront of the person, centered at roughly their center) and the movement is mostly just the arms.
the lights in the room are also a bit randomly arranged so cameras see different highlights
i have a 4070 laptop GPU or google collab
i have also already processed all the videos for world pose extraction. it is noisy but i could get some reference camera direction vectors from the torso normal. idk if that can speed things up or has any use for this task but just wanted you to be aware.

i want to turn each scene into a 4d gaussian splat. the alignment of the frames need to be optimized spatially and temporally. the usecase of that is to 1) preserve a volumetric recording that has wide support so viewers can explore different aspects of the performance and 2) render new videos from different camera angles so that i can run motion analysis or extract world pose or feed video / 4dgs / pose into a multimodal neural net or whatever

the goal for you right now is to find me the latest and best implementation of 4dgs that can work with my videos. i dont want a commerial software, instead some program or code or something that i can technically also play around with or tune. i want a script or something that should take the roughly syncronized videos and produce the 4d splat. the output format should be standard and widely supported. measures should be taken so that the output contains no or minimal unwanted artifacts.
if there are more constraints that i should specify for this task, ask me first.

#### questions from coding agent and my answers

**Q: How are the cameras' positions and intrinsics known across scenes in a recording session?**
**A:** by a scene, i mean one specific performance spanning a few seconds recorded by 4 cameras. The cameras are always static throughout all videos. The cameras do not move during the scene/recording session. one recording session was about 15-30 minutes long and many scenes were cut out of those long videos into short few second clips. the intrinsics and positions were never known. for the next recording session, the cameras were moved to copy the video to a PC. the next setup was similar for the same person but the camera positions and angles were not exactly the same. which clips were recorded in the same session is also lost but which clips involve the same person is known.

**Q: What output and viewer do you need to support?**
**A:** i want to preserve the output information and not discard any useful information that i would want to revert to in the future for any specific usecase. so i guess native is better. i want to publish all the splats and videos eventually for scientific works so thats why i asked for wide support but i dont want to compromise the information quality for anything. for one of my usecased, i'd prefer if there is point correspondence across the time dimension but honestly i only know some abstract ideas about 4dgs, not how it is optimized and stored, so again, dont let these amature specifications make me waste all that compute on short term objectives only

**Q: What should be reconstructed?**
**A:** i want to keep all information. masks are okay but not all videos are in the same room or background. sometimes the person is sitting in a chair or there are other objects in view. one usecase would be to cut out the person (and maybe the chair etc too) and move them to a different scene or location to create diverse views of the same action. i just dont want anyoverly simple rule based thing to do irreversible things to the output or add include stuff that isn't accurate. i also would prefer if the output scale is in meters or something so that a person is a realistic size for some of my usecases that directly work with the splats. but idk if that should be done during extraction or left for post processing.

**Q: What's your compute environment and per-scene time budget?**
**A:** windows11/WSL2 laptop + Colab + github_codespaces

### Message 2

the offsets no longer exists. all clips start from t=0 and contain one specific performance lasting 3 seconds on average. the time syncronization between different cameras should be under 2 or 3 frames. the 3d human pose extraction (mediapipe) that i ran previously also gave a segmentation output for each frame that has foreground for human but the quality is not amazing especially for non-front cameras but i guess it can be used with some mask dialation etc but it doen't mean that it must be used and replace a better method from the pipeline now. what matters with masking is that all parts of the human must be preserved (no chopped fingers etc) and some noise from the backgound is tolerable. also i intend to make the code for converting these clips to 4dgs public so this information from mediapipe should be optional and only used as a initializer if available. the videos are mostly 1080p but some cameras might be 480p.
we can try the leave one camera out for tuning our pipeline but eventually i'd obviously want all cameras to be used. for testing, we can also use time-holdout: hold out some frames, train without them, render at those times, and compare to the real frames. i have attached a sample scene with 4 videos, each about 2 seconds so that you can test stuff.
also it would be nice if the information about the cameras is also exported so that for example, later on, if i want to render a new angle, i know which angles to interpolate between.
just know that i dont want a lazy implementation. we can iterate but the final pipeline must be super high quality opensource code/repo/software  that produces super high quality 4d gaussian splats that anyone can use by simply calling a script on any number of uncalibrated videos that are almost syncronized. or more experienced programmers can customize and tune.
start working and keep me in the loop with the test results

### Message 3

each person is in like 800 scenes but it was recorded in different sessions. each session has the same clothes and camera angles but i dont have the session id for each video. but for the person the parameters are somewhat similar ig if that can help with initialization and speed up. should be optional for final pipeline that id publish.

```bash
run_4dgs.sh videos/scene_*_camera_*.mp4
```

optional flags to specify segmentation masks or camera direction vectors based on mediapipe torso normals or body pose world landmarks to set the scale in meters. optional flag to consider all scenes in the batch to be related (have similar camera parameters) so parameters from one scene can be used for initialization of the next scene or something. optional flag to specify output directory and other parameters like gpu/cpu iterations etc. no need to work extra to support moving cameras, thats totally optional, if it is readily available then sure but not a requirement.

and an html/js viewer file that can render the output `.4dgs` file and allow the user to interact with it in a browser. just open the html file, click button to specify the `.4dgs` file path or something and it shows a render with play button and other buttons and sliders and checkboxes for masks etc and has mouse and keyboard controls etc. some direction vectors for original camera angles (and positions?)labeled with source video file name.

a python file to read the `.4dgs` file and store the data in a class with numpy arrays or torch tensors or json something.

also some html/js that i can load in a jupyter notebook and render the `.4dgs` file in a cell output inline, and a sample notebook that does it with a sample `.4dgs` file.

and a markdown file with the structure of the `.4dgs` file.

i am willing to pour in compute and time to convert the video dataset to 4dgs but the output must be highest quality.

readme should describe how to run the pipeline locally or on colab and include a section on how to visualize and the file structure and a screeshot/recording of the viewer in action and the input videos.

### Message 4

final pipeline should have multiple options for a step. e.g. estimate camera angles and positions using mediapipe outputs, SIFT, VGGT and other approaches. use depth maps or other outputs from different options to initialize the gaussians.
e.g. an option to:

use mediapipe image body pose (x,y,depth), world body pose, and segmasks (run length encoding, thresholded at 0.5) to
  - estimate camera angles, positions, intrinsics , extrinsics, and/or anything else that can be estimated and is relevant to 4d gaussian splatting
  - something to set the scale of the final 4dgs output in meters
  - create person hull (for segmenting the person from the background/floaters in the final 4dgs)
  - map pixel/colors onto the person hull (use whatever triangulation/voronoi etc that is needed to split up the mask based on landmarks (note that landmarks reside inside the person hull)). the mapping of pixels/colors on the person hull here is just for initializing the 4d gaussians / point clouds.

mediapipe is a multistage detector for human bodies and body pose is available most often. face and hands often dropout due to camera angle, motion blur etc. even in bodypose, 4 torso landmarks (shoulders and hips) seem most stable to me because in this dataset, most of the motion is by arms and hands. (however i dont want to hardcode anything and want to keep things generic). in visualizations, the legs often seem to change angles and arms can flip up due to occlusions. in this dataset the cameras are static and the person stays standing or stitting in their place. some frames have weird artifacts where the person's width shrinks to zero, flips goes opposite and comes back to normal. in image landmarks, the x and y are normalized to [0,1] by the width and the height of the image. for the world coordinates, the origin is at the center of the hips and the units are in meters and the z axis is supposed to be the camera direction. since i made a rig with 4 cameras each roughly 40-80 degrees apart in azim and elev, the poses need to be aligned somehow. in my experiments, i just assumed the torso to be a plane and computed the normal to get some rough viewing directions. cam0 is directly in front of the person, labeled "front" in this dataset.
the outputs have been stored in a json file per camera per scene for every timestamp of a video. but we start with only a single timestamp from 4 camera angles and implement functions for all params that can be derived from mediapipe outputs. then we can apply them to all timestamps and get the average or something for the whole clip.
the output can be like {"timestamp_ms": 1500, "estimates_or_whatever": {...}}. idk what is the best way to store the hull or depth map for the pixels or whatever or whether it would be better to just create it at runtime. if the raw video is not attached, for testing the color/pixel mapping, just make up a frame with different colors for the foreground and background for each camera based on the seg_masks.
i need to be able to visualize all of these too but in a separate module, reading directly from the serialized outputs.

in my dataset, legs/knees are not that important. however generalization is better. so maybe use a weightage for each landmark.
take good care of left and right as it is hard to determine just from the coordinates. the filenames have a text label that specifies rough position of the camera like right-high or front-low etc.
i am attaching another scene that you can analyze and test to make these modules generalize better.
in this dataset, the videos have constant frame rate per camera but different cameras have different frame rates, and the time syncronization between different cameras should be under 3-5 frames.
also different cameras for different scenes can have different spatial resolutions so keep that general.
since the actual data has a temporal dimension and i want  **4** d gaussian splatting, and the cameras are actually static in real life, we need to average the camera params per scene and also do noise analysis across time
in the 3d hull/pointcloud visualization, i want to inspect different timestamps.
also, for this step, do not use the video frames for any optimization, SIFT etc, only for putting colors on the hull (4dgs point cloud initializer), this step should only utilize the mediapipe outputs. this module should only depend on mediapipe output jsons, align the poses in time, figure out cameras, make hulls, and only use the RGB frames from videos to create the color point cloud or whatever output you've decided
if your time alignment tests take too much time, you can just add a configurable parameter for max limit on how far along the time sync should be tested (the dataset can be expected to be roughly syncronized already).
also if a lot of consecutive frames are missing then don't interpolate the pose vectors/landmarks for those timestamps and just skip. the cameras will be averaged across all timestamps of the clip anyway. also i guess all hulls and clouds should use those final stable cameras (only, instead of per timestamp), right? for my dataset the cameras are static but idk if that is good for generalization.. maybe a flag for moving cameras? (which we will ignore for now).

why is calibration taking forever to execute just for one scene???? it seems stuck at "calibrating from {len(frames)} synchronised frame(s)". 
is estimating for different timestamps seperately and then averaging better or is jointly optimizing across all timestamps and directly figuring out one best cam for the whole clip (that assumes static cam) better??? figure out what is better and do that.
the filenames can contain other stuff but there is underscore separated part that can specify the camera like blah_blah-blah_front-low
for up vector, add an option to use an average/combination of all these existing options ["feet", "shins", "torso", "camera"], whichever is available with reliability(e.g. landmark visibility).
which parts are useless for 4dgs? shouldn't run by default
also print the standing height of the person
(is it possible to isolate the standing height estimation just from the original mediapipe json outputs so that i can quickly run it for 1000s of scenes. later i will average it for all scenes involving the same person and pass the same value when running the pipeline for any of that person's scenes)

The 3D skeleton in the visualization seems incredibly smooth, stable and nice (better than most input world landmarks). so Also export it as a JSON in the same template as the input JSONs. i'll use it in another project. i want only these nice 3D world coordinates in that file, not the image landmarks or seg_masks or face blend shapes or whatever. Body pose is available for most frames, however, i want the hands and face landmarks too, applied the same process and in the same quality. but processing them shouldn't change any other expected outcome of the pipeline, just the new JSON output. it is okay if some frames don't have hands or face or whatever if info in the input JSONs isn't reliable enough. for face, i only care about the landmarks mentioned in the contours in the metadata but if you filter the face landmarks in the frames key, update the indexes in the metadata contours accordingly.
in the metadata of that JSON file export, include the camera names, 3D positions, unit direction vectors, those little camera meshes too (rectangular base pyramids), and intrinsics/extrinsics or whatever params you have estimated for each camera. also include the estimated standing height of the person in meters.
now that you have this extended skeleton now, use this in the viewer instead. in the viewer, handle the frames with missing hands/face too without fabricating them.

### Message 5

I experimented with VGGT-omega (1B) which returns the depth map and camera intrinsics/extrinsics from any number of images. in the experiments, i selected 4 timestamps from the total duration and gathered one frame from each of the 4 cameras. on local machine, it took 12 minutes to process 16 frames (4 timestamps x 4 cameras) and 10-40 seconds for 4 frames (1 timestamp x 4 cameras). the model outputs depthmap and camera params for each frame and all were saved in safetensors with the frame name (timestamp, camera, scene etc) in metadata as a list of strings. the model also resizes the frames and the depth map is the same dimension. the resized inputs are also saved in the safetensor and the original input resolution as well. the depthmaps and the images can be used to initialize the 4dgs pointclouds maybe for each timestamp or maybe all combined. the cameras params are slightly different for each frame from the same camera and need to be averaged or something across time per camera. the depthmaps come with a confidence score which were min-max normalized to 0-255 and converted to uint8 but each frame's min and max depth_conf was saved as flaot32 (original model output dtype). upon visualization, it seems the conf is lowest near the edges of the person and when projected to 3d, those pixels float in between the person and the background. conf is also low on the arm in frames it has motion blur.

haven't tested on colab or other scenes yet.

the output scale is not metric, MapAnything model produces a prediction for the scale in meters (alongside other camera parameters and other outputs) that can be applied but the model was too heavy to run on my laptop.

### Message 6

- use mediapipe and vggt in tandem to estimate the metric scale of the scene in meters.
- maybe combine the height estimate (avg standing height across all scenes of same person) from mediapipe and its camera estimates to set the scale for vggt or SIFT or whatever other approaches

### Message 7

mediapipe segmentation masks and camera angles and depth maps from vggt-omega were used to create a convex hull just to see the if person will be easily segmented in the 4dgs output from the room. mediapipe segmentation masks can be very noisy for some cases (camera angles, motion blur etc) and when they were saved, a threshold of 0.5 was applied. should try out other segementation models (must preserve hands and fingers). even dialation on masks is okay. the end goal of segmentation is to move the person to a different background but the actual performance must be preserved.

### Message 8

upon visualization of point clouds from vggt-omega depthmaps, the roof and floor are visible in the renders and can be used to convert the scale to meters. maybe slide, ransac, and fit horizontal planes to top and bottom of the scene to find the roof and floor, cross check with measurements from other scenes of the same room, set a room height.
mediapipe world landmarks are also in meters so in tandem with the image landmarks they can be used to find a scale. although the world landmarks are noisy.

### Message 9

since all 4 cameras have different FPS, i used a GCD and a related method to find timestamps that are common to all cameras. mediapipe pose landmarks can further be used to find frames where there isn't motion blur (wrist distance traveled over time has near 0 gradient)

### Message 10

another option to use mediapipe image landmarks and a given radius per landmark to specify high priority regions for the 4dgs optimization. (hands are important, face should have an option to be blurred, maybe preserve lips or eyes or nose upon specification. see vertex and contour names inside the metadata key of a mediapipe output file).

### Message N-1

the visualizer: just a single html/js file that has a file(s) selector, a side bar with different sections, each section has a control panel for the visualization parameters and a gallery of all the files that have been selected so far. select a specific file from the gallery list, and it will show up on the main viusalzer in the page body. a section for each kind of data type. so far i have videos, frames, mediapipe, vggt-omega. eventually i need the visualizer for 4D gaussian splats and that should be the eventual default. but i also want to be able to visualize intermediate data. video and frames are straight forward.

the mediapipe outputs are stored as json. it contains world landmarks, image landmarks and segmentation masks. the image landmarks also have depth. so maybe two 3D plots (world, image) and one 2D image with segmentation mask and just x,y of image landmarks. the metadata key contains the vertex names and face landmarks contours. no need to plot all 400+ face landmarks, just the contours are enough. mediapipe is multistage detector so some frames do not have a detection either pose or hands etc so that needs to be handled. for connecting the pose landmarks and hand landmarks, use contours like: _______________

the vggt outputs are in safetensors. it contains camera params (intrinsics/extrinsics), the depth maps, corresponding input frames, names of the frames in the metadata, the frame name itself contains the timestamp, scene_id and camera_id. i want to visualize the camera as a small pyramid with correct position, direction, and the aspect ratio of the captured frame. a very very transparent dotted line from the camera position and following the camera directions for a reasonable length. the point cloud based on all the depth maps and pixel values of the frames. control panel should be able to set the stride or select cameras to include or thresholds to filter out floaters. sometimes a safetensor file may contain multiple timestamps or sometimes a single timestamps. the file is ~2 MB per frame so 4timestamps x 4cameras file would be 32MB. figure out something efficient because when i used plotly in python to write down whole scatter3d point clouds in a file for each timestamp, each timestamp took a while to render, but then could be rotated smoothly but pressing next/prev/play again took a lot of time to render a new frame.

if multiple files (of the same type) are selected from the gallery (checkboxes), they should be just chained. for vggt, try to merge the files and sort, if the scene_id and timestamp are available, otherwise just the order of the files. mark the numbers on the file when selected.

a seekbar, pause/play, next and prev buttons to render different timestamps. the animation should be quick and i should be able to do the 3D rotations/translations with the mouse cursor. and walk around with the arrow keys or WASD. the x,y,z axis should be drawn somewhere with ticks to indicate the direction and scale (for all kind of 3D/4D plots).

some instructions as well. it should work if i open the html in a browser like chrome and also in VS code. dont use any dependency with a potential future security vulnerability etc

the current hierarchy is:
  |--> viewer.html
  '--> data
     |--> videos
     |--> frames
     |--> mediapipe
     |--> vggt_omega
     '--> fdgs

in the final visualizer, have 2 separate seekbars, one for the actual data and one for predetermined camera flight paths. a dropdown to select which camera flight path to use. interpolate (linear or spline) the positions and angles through the defined keyframes. have separate camera speed selector and video speed selector. flight path is applicable to all renders with 3 spatial dimensions (mediapipe, vggt, 4dgs).
example flights: 
- flight 1: border (linear interpolation):
  - start from left[-high] and go
    - to right[-high] 
    - to front-low 
    - to left[-high]
- flight 2: spiral (spline interpolation):
  - start from front and go to
    - to midpoint of front and right[-high]
    - to midpoint of front and front-low
    - to midpoint of front and left[-high]
    - to midpoint of left[-high] and right[-high]
    - to midpoint of right[-high] and front-low
    - to midpoint of front-low and left[-high]
    - to midpoint of front, left[-high], and right[-high]
    - to midpoint of front, right[-high], and front-low
    - to midpoint of front-low, front-low, and left[-high]
    - to front
- flight 3: random (spline)
  - just select random points (one for each keyframe) inside the tetrahedron formed by the 4 cameras and fit a smooth curve through them
  - above should work fine for position but i don't know about the angles... maybe always point towards the intersection of the original camera directions..
  - always start and end at the front camera and sort the points somehow (e.g. choose the nearest one from current whcih hasn't been visited already)
- flight 4: random vertex (linear):
  - start from one of the original cameras position/direction
  - go to another original camera position/direction which wasn't the previous one

also, when mediapipe derived camera angles/hulls can be produced, they should also be able to be visualized

the webpage should look modern and cool too.

### Message N

When running the pipelines, i want to be able to specify the all the videos to be processed and which videos belong together i.e. specify hundreds of scenes and all videos/params belonging to a scene.
I dont want any part of my pipeline to be hardcoded around the specific conventions of my data like camera names or durations or whatever, keep it generic but still easy to specify my conventions.

all of the existing code was developed by an old weaker AI model and a mid human so try to come up with improvements instead of becoming restricted by current implementations.
Although, i have small token budgets and daily limits so divide everything that needs to be done according to all these requirements and create a tasks checklist file. each task should atmost require half of standard daily token limit. do one task at a time and that would correspond to a commit after i review it. feel free to update the tasks checklist in anyway along the way.

### Message N+1

clone this repo:
https://github.com/sign-language-translator/gaussian-splatting-4d.git

and download this release for the dummy data:
https://github.com/sign-language-translator/gaussian-splatting-4d/releases/download/v0.0.1/sample_data.zip

completly read the `PROMPTS.md` file, understand the final version of the requirements despite the redundencies, check what has already been done and check for bugs and failure cases. read/create/update the tasks checklist md file. pick one task and complete it. also document the repo/checklist accordingly for ease of use by LLMs and handoff to future coding agents. the total chosen work for one task must be less than half of the standard daily token limit. if we are interacting via a web interface then give me a git diff that i can download and apply on my local repository. let me know whatever you cannot run in your environment and i'll update the sample data zip release.
