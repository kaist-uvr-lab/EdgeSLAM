#ifndef SEMANTIC_LABEL_H
#define SEMANTIC_LABEL_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <SLAM.h>
#include <ConcurrentMap.h>

namespace EdgeSLAM {
	class SemanticConfidence {
	public:
		SemanticConfidence();
		SemanticConfidence(bool _isthing);
		virtual ~SemanticConfidence();
	public:
		void Add(float f, int c = 1);
	public:
		std::atomic<float> conf;
		std::atomic<int> count;
		bool isthing;
	};
	class ObjectLabel {
	public:
		ObjectLabel();
		virtual ~ObjectLabel();

	public:
		ConcurrentMap<int, int> LabelCount;
	private:

	};
	class SemanticLabel {
	public:
		SemanticLabel();
		virtual ~SemanticLabel();

	public:
		ConcurrentMap<int, int> LabelCount;
	private:

	};
	class SemanticConfLabel {
	public:
		SemanticConfLabel();
		virtual ~SemanticConfLabel();
	public:
		void Update(int _label, float _conf, bool _bIsThing);
	public:
		ConcurrentMap<int, SemanticConfidence*> LabelConfCount;
		std::atomic<int> label;
		std::atomic<float> maxConf;
	private:
	};
}


#endif

