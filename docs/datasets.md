# Best Melanoma Datasets for Machine Learning

The landscape of melanoma skin cancer datasets has evolved dramatically, with several large-scale, high-quality options now available that exceed your 10,000+ image requirement. **The SLICE-3D 2024 dataset emerges as the clear leader with over 400,000 images**, while established datasets like SIIM-ISIC 2020 and BCN20000 provide excellent alternatives with robust clinical validation.

## Large-Scale Primary Datasets (>10,000 Images)

### SLICE-3D 2024 Challenge Dataset
**Source:** ISIC Archive (https://challenge2024.isic-archive.com/)  
**Total Images:** 401,059 training images  
**Classification:** Binary (malignant vs benign skin cancer)  
**Image Quality:** 15mm×15mm crops from 3D total body photographs, smartphone-comparable quality  
**Access:** Creative Commons Attribution-Non Commercial 4.0 International License  
**Hosting Sources:** Multi-institutional (Hospital Clínic Barcelona, Memorial Sloan Kettering, University of Queensland, Melanoma Institute Australia, Medical University of Vienna)  
**Notable Features:** Largest publicly available dataset, designed for telehealth applications, extracted from 3D photography systems  
**Download:** Available through ISIC Archive with API access  
**DOI:** https://doi.org/10.34970/2024-slice-3d

### SIIM-ISIC 2020 Challenge Dataset  
**Source:** ISIC Archive (https://challenge2020.isic-archive.com/)  
**Total Images:** 33,126 dermoscopic training images  
**Patient Coverage:** 2,056 patients (20.8% with melanoma, 79.2% benign)  
**Classification:** Binary melanoma classification with patient-level context  
**Image Quality:** High-resolution dermoscopic images in DICOM and JPEG formats  
**Access:** CC-BY-NC license, requires registration  
**Notable Features:** Patient-centric approach with average 16 images per patient, enables contextual "ugly duckling" analysis  
**Temporal Component:** Multiple lesions per patient provide limited temporal context  
**Download:** Training data (15.3GB DICOM), Test data (6.7GB)  
**DOI:** https://doi.org/10.34970/2020-ds01

### BCN20000 Dataset
**Source:** Hospital Clínic Barcelona (https://api.isic-archive.com/collections/249/)  
**Total Images:** 18,946 high-quality dermoscopic images  
**Patient Coverage:** 5,583 skin lesions collected 2010-2016  
**Classification:** 8 diagnostic categories plus out-of-distribution class (nevus, melanoma, basal cell carcinoma, solar lentigo, actinic keratosis, squamous cell carcinoma, dermatofibroma, vascular lesion)  
**Image Quality:** High-resolution dermoscopic images from tertiary referral center  
**Access:** Creative Commons Attribution 4.0 International (CC-BY 4.0)  
**Notable Features:** "Dermoscopic lesions in the wild" including challenging cases (nails, mucosa, hypopigmented lesions), reflects real clinical practice  
**DOI:** https://doi.org/10.6084/m9.figshare.24140028.v1

### DERM12345 Dataset
**Source:** Turkish multi-institutional collaboration  
**Total Images:** 12,345 high-resolution dermoscopic images from 1,627 patients  
**Classification:** 5 super classes, 15 main classes, 40 subclasses (most detailed classification system available)  
**Image Quality:** Multiple dermatoscope systems (MoleMax HD, FotoFinder, DermLite)  
**Access:** Publicly available, collected 2008-2021  
**Notable Features:** Most comprehensive subclassification system, diverse Turkish population, published in Nature Scientific Data 2024  
**Geographic Diversity:** Europe-Asia transition zone population

### ISIC 2019 Dataset
**Source:** ISIC Archive/Kaggle  
**Total Images:** 25,331 images  
**Classification:** 9 diagnostic categories  
**Composition:** Combines HAM10000 + BCN20000 + MSK datasets  
**Access:** Publicly available through multiple platforms  
**Notable Features:** Multi-source compilation providing good diversity

## Established Reference Datasets

### HAM10000 Dataset
**Source:** Medical University of Vienna & University of Queensland  
**URL:** https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T  
**Total Images:** 10,015 dermoscopic images  
**Classification:** 7 diagnostic categories (actinic keratoses, basal cell carcinoma, benign keratosis, dermatofibroma, melanoma, melanocytic nevi, vascular lesions)  
**Validation:** >50% confirmed by histopathology, remainder by expert consensus or confocal microscopy  
**Access:** Non-commercial use, available through ISIC Archive and Harvard Dataverse  
**Notable Features:** Gold standard for benchmarking, 20 years of collection, excellent ground truth validation  
**Limitations:** Exactly meets but doesn't exceed 10,000 image threshold, biased toward melanocytic lesions

## Temporal/Longitudinal Datasets

### 3DBodyTex with Skin3D Annotations
**Source:** University of Luxembourg (https://github.com/jeremykawahara/skin3d)  
**Total Images:** 400 3D textured meshes with >25,000 manual lesion annotations  
**Temporal Component:** Cross-pose tracking of same lesions across different body positions  
**Classification:** Pigmented skin lesion tracking with correspondence IDs  
**Access:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0  
**Notable Features:** **Only large-scale dataset with true spatial-temporal tracking**, 3D mesh format enables advanced analysis  
**Technical Quality:** High-resolution 3D textured meshes with consistent spatial relationships

### Sequential Digital Dermoscopic Imaging (SDDI) Collections
**SDDI1 (Basel):** 580 images from 116 lesions, 5 time points per lesion  
**SDDI2 (Vienna):** 458 images from 229 lesions, 2 time points per lesion  
**SDDI-Alfred:** 730 images in 179 sequences showing melanoma progression  
**Access:** SDDI1 publicly available, others require institutional permission  
**Notable Features:** True longitudinal progression tracking, binary change detection labels

### Brisbane Naevus Surveillance Study (NSSI)
**Total Images:** 29,832 dermoscopic images over 3 years  
**Patients:** 1,254 individuals with up to 7 time points at 6-month intervals  
**Access:** Private dataset, requires research agreement  
**Notable Features:** Largest temporal dataset but restricted access

## Specialized and Emerging Datasets

### MRA-MIDAS Dataset
**Source:** Stanford University & Cleveland Clinic  
**Format:** Multimodal (dermoscopic + clinical smartphone images at 15cm and 30cm)  
**Validation:** Extensive histopathologic confirmation by board-certified dermatopathologists  
**Access:** Public release with Creative Commons licensing (DOI: 10.71718/15nz-jv40)  
**Notable Features:** First systematically-paired dermoscopic and clinical images, rich clinical metadata including Fitzpatrick skin type

### Diverse Dermatology Images (DDI)
**Source:** Stanford Clinics  
**Total Images:** 656 images from 570 patients  
**Unique Feature:** Balanced representation across skin tones (Fitzpatrick I-VI)  
**Validation:** All biopsy-proven diagnoses  
**Purpose:** Addressing algorithmic bias across diverse skin tones

## Secondary Options (Photos Without Labels)

### Cancer Moonshot Biobank - Melanoma Collection
**Source:** The Cancer Imaging Archive (TCIA)  
**Total Images:** 28,525 radiology images + 54 pathology images  
**Format:** Multi-modal (CT, PT, US, WSI) with temporal metadata  
**Access:** Publicly available through TCIA (requires registration)  
**DOI:** https://doi.org/10.7937/GWSP-WH72

## Access and Technical Specifications

### Free Access Datasets
- **SLICE-3D 2024, SIIM-ISIC 2020, BCN20000, DERM12345, HAM10000, ISIC 2019**
- All require registration but no institutional approval
- Available through ISIC Archive API for programmatic access

### License Requirements
- Most use **CC-BY-NC** (non-commercial) attribution
- Some newer datasets use **CC-BY 4.0** allowing commercial use
- Government datasets typically have more restrictive access

### Technical Details
- **Image formats:** DICOM (with metadata), JPEG (standardized)
- **Resolutions:** 224×224 to 6000×4000 pixels, typically 768×560+
- **Metadata:** Patient demographics, lesion location, Fitzpatrick skin type, clinical history
- **API access:** ISIC Archive provides programmatic dataset retrieval

## Key Recommendations

**For maximum dataset size:** Use **SLICE-3D 2024** (401,059 images) as your primary training set, potentially combined with **SIIM-ISIC 2020** (33,126 images) for additional dermoscopic validation.

**For temporal progression analysis:** **3DBodyTex + Skin3D** is your best publicly available option with true longitudinal tracking capabilities, though SDDI collections offer more traditional temporal sequences if you can obtain access.

**For clinical diversity:** **BCN20000** provides the most challenging real-world cases, while **MRA-MIDAS** offers the best multi-modal approach combining dermoscopic and smartphone photography.

**For benchmarking:** **HAM10000** remains the gold standard reference, though newer datasets exceed its size and diversity.

The landscape strongly favors the ISIC ecosystem for large-scale training, with most datasets now exceeding your 10,000 image threshold while maintaining high clinical validation standards. The recent availability of 400,000+ image datasets represents a significant leap forward for melanoma classification research.