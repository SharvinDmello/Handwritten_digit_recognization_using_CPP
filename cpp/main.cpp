#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <cmath>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

static bool compareRectByX(const cv::Rect& a, const cv::Rect& b) {
    return a.x < b.x;
}

std::vector<cv::Rect> extract_boxes_from_binary(const cv::Mat& bin_img) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(bin_img, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Rect> boxes;
    for (const auto& c : contours) {
        cv::Rect r = cv::boundingRect(c);
        if (r.width < 5 || r.height < 5) continue;
        boxes.push_back(r);
    }

    std::sort(boxes.begin(), boxes.end(), compareRectByX);
    return boxes;
}

// MNIST-style preprocess: center digit in 28x28, scale longest side to 20px
std::vector<float> preprocess_char(const cv::Mat& roi_gray_in) {
    cv::Mat roi_gray;

    if (roi_gray_in.channels() == 3) {
        cv::cvtColor(roi_gray_in, roi_gray, cv::COLOR_BGR2GRAY);
    } else {
        roi_gray = roi_gray_in.clone();
    }
    if (roi_gray.type() != CV_8U) {
        roi_gray.convertTo(roi_gray, CV_8U);
    }

    cv::Mat bin;
    cv::threshold(roi_gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    std::vector<cv::Point> pts;
    cv::findNonZero(bin, pts);
    if (pts.empty()) {
        return std::vector<float>(1 * 1 * 28 * 28, 0.0f);
    }

    cv::Rect bbox = cv::boundingRect(pts);
    cv::Mat digit = bin(bbox);

    int h = digit.rows;
    int w = digit.cols;

    int new_h, new_w;
    if (h > w) {
        new_h = 20;
        new_w = static_cast<int>(std::round(w * (20.0 / h)));
    } else {
        new_w = 20;
        new_h = static_cast<int>(std::round(h * (20.0 / w)));
    }
    if (new_w <= 0) new_w = 1;
    if (new_h <= 0) new_h = 1;

    cv::Mat resized;
    cv::resize(digit, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_AREA);

    cv::Mat canvas_float = cv::Mat::zeros(28, 28, CV_32F);

    int x = (28 - new_w) / 2;
    int y = (28 - new_h) / 2;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x + new_w > 28) new_w = 28 - x;
    if (y + new_h > 28) new_h = 28 - y;

    cv::Mat roi_canvas = canvas_float(cv::Rect(x, y, new_w, new_h));

    cv::Mat resized_float;
    resized.convertTo(resized_float, CV_32F, 1.0f / 255.0f);
    resized_float(cv::Rect(0, 0, new_w, new_h)).copyTo(roi_canvas);

    std::vector<float> tensor(1 * 1 * 28 * 28);
    std::memcpy(tensor.data(), canvas_float.data, 28 * 28 * sizeof(float));
    return tensor;
}

int infer_digit(
    Ort::Session& session,
    Ort::MemoryInfo& memory_info,
    const std::vector<float>& input_tensor_values
) {
    std::array<int64_t, 4> input_shape = {1, 1, 28, 28};

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(input_tensor_values.data()),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    const char* input_names[] = {"input"};
    const char* output_names[] = {"logits"};

    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );

    float* logits = output_tensors[0].GetTensorMutableData<float>();

    int predicted = 0;
    float max_logit = logits[0];
    for (int i = 1; i < 10; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            predicted = i;
        }
    }
    return predicted;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <onnx_model_path> <image_path>\n";
        return 1;
    }

    std::string model_path = argv[1];
    std::string image_path = argv[2];

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "handwriting_ocr");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        Ort::Session session(env, model_path.c_str(), session_options);

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator,
            OrtMemTypeDefault
        );

        cv::Mat img = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            std::cerr << "Failed to load image: " << image_path << "\n";
            return 1;
        }

        // Determine background polarity (bright vs dark)
        double mean_val = cv::mean(img)[0];
        bool bright_background = mean_val > 128.0;
        std::cout << "Mean intensity: " << mean_val
                  << " -> bright_background=" << (bright_background ? "true" : "false") << "\n";

        // Segment characters from binary image
        cv::Mat bin_seg;
        if (bright_background) {
            cv::threshold(img, bin_seg, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        } else {
            cv::threshold(img, bin_seg, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        }

        auto boxes = extract_boxes_from_binary(bin_seg);
        if (boxes.empty()) {
            std::cerr << "No valid character boxes found.\n";
            return 1;
        }

        // Visualize detected boxes
        cv::Mat vis;
        cv::cvtColor(img, vis, cv::COLOR_GRAY2BGR);
        for (const auto& r : boxes) {
            cv::rectangle(vis, r, cv::Scalar(0, 0, 255), 1);
        }
        cv::imwrite("debug_boxes.png", vis);

        // Recognize each character, fixing polarity for MNIST-style model
        std::string result;
        int index = 0;
        for (const auto& r : boxes) {
            cv::Mat roi_gray = img(r).clone();

            if (bright_background) {
                cv::bitwise_not(roi_gray, roi_gray);
            }

            auto input_tensor_values = preprocess_char(roi_gray);
            int digit = infer_digit(session, memory_info, input_tensor_values);
            result.push_back(static_cast<char>('0' + digit));

            cv::Mat debugMat(28, 28, CV_32F, const_cast<float*>(input_tensor_values.data()));
            cv::Mat debugU8;
            debugMat.convertTo(debugU8, CV_8U, 255.0);
            std::string fname = "digit_" + std::to_string(index) + ".png";
            cv::imwrite(fname, debugU8);

            ++index;
        }

        std::cout << "Recognized sequence: " << result << "\n";
        std::cout << "Saved " << index << " digit crops as digit_0.png, digit_1.png, ...\n";
        std::cout << "Saved debug_boxes.png for visualization.\n";

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Std exception: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
