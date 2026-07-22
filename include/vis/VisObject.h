#ifndef EDGE_SLAM_VISUALIZE_OBJECT_H
#define EDGE_SLAM_VISUALIZE_OBJECT_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <mutex>
#include <ConcurrentMap.h>
#include <ConcurrentSet.h>
#include <atomic>

namespace EdgeSLAM {
	namespace Visualization {
		class VisObject {
		public:
			VisObject():mbNeedVis(false){}
			virtual ~VisObject(){}
		public:

			void SetData(cv::Mat& _data);
			void GetData(cv::Mat& _data);

			std::atomic<bool> mbNeedVis;

			int id;
			cv::Scalar color;

			int fontsize;
			int width;

		private:
			std::mutex mMutex;
			cv::Mat data;
		};
	}
}
#endif