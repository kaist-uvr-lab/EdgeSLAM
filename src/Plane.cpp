#include <Plane.h>
#include <random>
#include <SLAM.h>
#include <User.h>
#include <Map.h>
#include <KeyFrame.h>
#include <MapPoint.h>
#include <Segmentator.h>
#include <SearchPoints.h>
#include <FeatureTracker.h>
#include <Utils.h>
#include <Utils_Geometry.h>

namespace EdgeSLAM {

	Plane::Plane() :mbInit(false), mbParallel(false) {
		matPlaneParam = cv::Mat::zeros(4, 1, CV_32FC1);
		normal = matPlaneParam.rowRange(0, 3);
		distance = matPlaneParam.at<float>(3);
	}
	Plane::~Plane() {

	}
	void Plane::SetParam(cv::Mat m) {
		std::unique_lock<std::mutex> lockTemp(mMutexParam);
		matPlaneParam = cv::Mat::zeros(4, 1, CV_32FC1);
		matPlaneParam = m.clone();

		normal = matPlaneParam.rowRange(0, 3);
		distance = matPlaneParam.at<float>(3);
		norm = normal.dot(normal);
		normal /= norm;
		distance /= norm;
		norm = 1.0;

		normal.copyTo(matPlaneParam.rowRange(0, 3));
		matPlaneParam.at<float>(3) = distance;

	}
	void Plane::SetParam(cv::Mat n, float d) {
		std::unique_lock<std::mutex> lockTemp(mMutexParam);
		matPlaneParam = cv::Mat::zeros(4, 1, CV_32FC1);
		normal = n.clone();
		distance = d;
		norm = normal.dot(normal);
		normal.copyTo(matPlaneParam.rowRange(0, 3));
		matPlaneParam.at<float>(3) = d;
	}
	void Plane::GetParam(cv::Mat& n, float& d) {
		std::unique_lock<std::mutex> lockTemp(mMutexParam);
		n = normal.clone();
		d = distance;
	}
	cv::Mat Plane::GetParam() {
		std::unique_lock<std::mutex> lockTemp(mMutexParam);
		return matPlaneParam.clone();
	}

}