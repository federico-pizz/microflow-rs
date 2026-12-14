use microflow::buffer::Buffer2D;
use microflow_macros::model;
use nalgebra::matrix;

#[model("models/person_detect.tflite")]
struct PersonDetect;

#[test]
fn person_detect_model() {
    let input = [Buffer2D::from_element([0.5])];
    // Was 0.8046875, 0.1953125 before TFLite's stride-2 "same" padding (0 before, 1 after)
    // was fixed in TensorView; that value came from the off-by-one padding.
    let output = matrix![0.71875, 0.28125];
    assert_eq!(PersonDetect::predict(input), output);
}
