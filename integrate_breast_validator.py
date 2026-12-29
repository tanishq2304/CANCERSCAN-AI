from pathlib import Path
p=Path('app.py')
s=p.read_text(encoding='utf-8')
if 'from breast_image_validator import load_breast_image_validator, validate_mammogram' not in s:
    anchor='from breast_localization import load_breast_unet, predict_breast_roi'
    if anchor not in s: raise SystemExit('Could not find breast_localization import; no changes made.')
    s=s.replace(anchor, anchor+'\nfrom breast_image_validator import load_breast_image_validator, validate_mammogram',1)
if 'BREAST_VALIDATOR_PATH' not in s:
    anchor='CHEST_VALIDATOR_THRESHOLD = 0.80'
    if anchor not in s: raise SystemExit('Could not find chest validator configuration; no changes made.')
    s=s.replace(anchor, anchor+'\nBREAST_VALIDATOR_PATH = ROOT / "saved_models" / "breast_image_validator.pth"',1)
if 'def load_breast_image_validator_cached' not in s:
    anchor='@st.cache_resource(show_spinner=False)\ndef load_chest_xray_validator'
    loader='''@st.cache_resource(show_spinner="Loading mammogram image validator...")
def load_breast_image_validator_cached(checkpoint_path_string):
    return load_breast_image_validator(checkpoint_path_string)


'''
    if anchor not in s: raise SystemExit('Could not find chest validator loader; no changes made.')
    s=s.replace(anchor,loader+anchor,1)
# Insert gate at the beginning of Analyze click, before lung gate/classifier.
anchor='''            # Lung uploads must pass the separate image-type validator first.
            # Breast Detection is intentionally unaffected.
            if module == "Lung":'''
replacement='''            # Mammogram image-type gate: reject non-mammograms before any breast model runs.
            if module == "Breast":
                try:
                    with st.spinner("Validating mammogram image type..."):
                        (bv_model, bv_device, bv_labels, bv_size,
                         bv_preprocessing, bv_threshold) = load_breast_image_validator_cached(
                            str(BREAST_VALIDATOR_PATH)
                        )
                        bv_result = validate_mammogram(
                            image, bv_model, bv_device, bv_labels,
                            bv_preprocessing, bv_threshold
                        )
                    st.subheader("Mammogram Image Validation")
                    st.metric("Mammogram confidence", f"{bv_result['mammogram_score']:.2%}")
                    st.progress(float(bv_result["mammogram_score"]))
                    st.caption(f"Acceptance threshold: {bv_result['threshold']:.0%}")
                    if not bv_result["accepted"]:
                        st.error("Image rejected: upload a genuine mammogram. Breast classification and U-Net localization were not run.")
                        st.stop()
                    st.success("Mammogram accepted by the image-type validator. Proceeding to breast analysis.")
                except Exception as exc:
                    st.error("Mammogram validation could not be completed. Breast analysis has been blocked.")
                    st.caption(str(exc))
                    st.stop()

            # Lung uploads continue to use their separate chest-X-ray validator.
            if module == "Lung":'''
if 'Mammogram image-type gate' not in s:
    if anchor not in s: raise SystemExit('Could not find analysis gate insertion point; no changes made.')
    s=s.replace(anchor,replacement,1)
out=Path('app.py')
out.write_text(s,encoding='utf-8')
print('Updated app.py with mandatory mammogram validation gate.')
