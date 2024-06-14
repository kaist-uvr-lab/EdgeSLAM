#ifndef EDGE_SLAM_PLANE_H
#define EDGE_SLAM_PLANE_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <mutex>
#include <ConcurrentMap.h>

namespace EdgeSLAM {
	class SLAM;
	class MapPoint;
	class KeyFrame;
	class User;
	class Map;
	class Plane {
	public:
		Plane();
		virtual ~Plane();
	public:
		void SetParam(cv::Mat m);
		void SetParam(cv::Mat n, float d);
		void GetParam(cv::Mat& n, float& d);
		cv::Mat GetParam();
	public:
		KeyFrame* pRefKF;
		std::vector<MapPoint*> mvpMPs;
		bool mbParallel, mbInit;
	private:
		std::mutex mMutexParam;
		cv::Mat normal;
		float mfMinRange, mfMaxRange;
		float distance;
		float norm;
		cv::Mat matPlaneParam;
	};
}

#endif





