================================================================================================================
 Sea-thru dataset subset used in this project (dataset-sea-thru/)
================================================================================================================

Source
----------------------------------------------------------------------------------------------------------------
  D. Akkaynak, T. Treibitz. Sea-thru: A Method for Removing Water From Underwater Images. CVPR 2019.
  The authors' RGBD dataset: 5 sets (D1-D5), about 1100 underwater images. Each set holds linear images with no
  color correction and one range (depth) map per image, in meters.

  link: https://www.kaggle.com/datasets/colorlabeilat/seathru-dataset

  folders D1,...,D5, each with linearPNG/ and depth/:
    D1  Sony,  file names start at T_S02951
    D2  Sony,  file names start at T_S03585
    D3  Sony,  T_S04856 ... T_S04923 (68 images)
    D4  Nikon, prefix RGT_            (no image of this project)
    D5  Nikon, LFT_3374 ... LFT_3416

Folder layout
----------------------------------------------------------------------------------------------------------------
  linearPNG/<name>.png        linear RGB image, 16-bit PNG, no color correction
  depth/depth<name>.tif       range map [m], float TIFF; 0 / non-finite = no range (open water, SfM holes)

Set properties (Sea-thru paper, Table 1)
----------------------------------------------------------------------------------------------------------------
  Set  Scene    Depth   Angle    B_c    Water    # images  Camera             Lens
  ---  -------  ------  -------  -----  -------  --------  -----------------  ---------------------------
  D1   reef     10 m    down     low    clear    559       Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  D2   reef     10 m    down     high   clear    318       Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  D3   reef     4 m     all      low    clear     68       Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  D4   canyon   4-9 m   down     high   turbid   153       Nikon D810         Nikkor 35mm f/1.8
  D5   reef     5 m     forward  med    clear     59       Nikon D810         Nikkor 35mm f/1.8

  Depth = water depth of the dive; Angle = camera viewing direction; B_c = amount of backscatter.

Images of this project (17), by set
----------------------------------------------------------------------------------------------------------------
  Image      Set  Scene    Depth   Angle    B_c    Water    Camera             Lens
  ---------  ---  -------  ------  -------  -----  -------  -----------------  ---------------------------
  T_S03082   D1   reef     10 m    down     low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S03119   D1   reef     10 m    down     low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S03272   D1   reef     10 m    down     low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S03643   D2   reef     10 m    down     high   clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S03647   D2   reef     10 m    down     high   clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S03681   D2   reef     10 m    down     high   clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S04901   D3   reef     4 m     all      low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S04910   D3   reef     4 m     all      low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S04915   D3   reef     4 m     all      low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S04916   D3   reef     4 m     all      low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S04919   D3   reef     4 m     all      low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  T_S04923   D3   reef     4 m     all      low    clear    Sony a7R Mk III    Sony FE 16-35mm f/2.8 GM
  LFT_3374   D5   reef     5 m     forward  med    clear    Nikon D810         Nikkor 35mm f/1.8
  LFT_3395   D5   reef     5 m     forward  med    clear    Nikon D810         Nikkor 35mm f/1.8
  LFT_3411   D5   reef     5 m     forward  med    clear    Nikon D810         Nikkor 35mm f/1.8
  LFT_3412   D5   reef     5 m     forward  med    clear    Nikon D810         Nikkor 35mm f/1.8
  LFT_3416   D5   reef     5 m     forward  med    clear    Nikon D810         Nikkor 35mm f/1.8

Notes
----------------------------------------------------------------------------------------------------------------
  - D5 is the only forward-looking set: its scenes reach far ranges and can show open water, where the range map
    has no value (a hole) D1-D3 look down at the reef.
  - D4 (turbid canyon) is not part of this subset.
  - The color charts in these scenes are used for the evaluation psi (Sea-thru Eq. 18), see main.py.
