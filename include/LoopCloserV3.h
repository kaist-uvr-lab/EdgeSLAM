#ifndef EDGE_SLAM_LOOP_CLOSER_V3_H
#define EDGE_SLAM_LOOP_CLOSER_V3_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <DBoW3.h>
#include <LoopClosingTypes.h>
#include <mutex>

namespace EdgeSLAM {
	class SLAM;
	class Map;
	class MapManager;
	class KeyFrameDB;
	class KeyFrame;
	class MapPoint;

	class LoopCloserV3 {
	public:
		LoopCloserV3();
		virtual ~LoopCloserV3();
		static void ProcessLoopClosing(SLAM* system, Map* map, KeyFrame* kf);
		bool NewDetectCommonRegions(KeyFrame* kf, KeyFrameDB* pKeyFrameDB, bool& bMergeDetected, bool& bLoopDetected);

	protected:
		bool DetectCommonRegionsFromBoW(KeyFrame* pKF, std::vector<KeyFrame*>& vpBowCand, KeyFrame*& pMatchedKF, KeyFrame*& pLastCurrentKF, BaseSLAM::Optimization::Sim3& g2oScw,
			int& nNumCoincidences, std::vector<MapPoint*>& vpMPs, std::vector<MapPoint*>& vpMatchedMPs);
		bool DetectCommonRegionsFromLastKF(KeyFrame* pCurrentKF, KeyFrame* pMatchedKF, BaseSLAM::Optimization::Sim3& gScw, int& nNumProjMatches,
			std::vector<MapPoint*>& vpMPs, std::vector<MapPoint*>& vpMatchedMPs);
		bool DetectAndReffineSim3FromLastKF(KeyFrame* pCurrentKF, KeyFrame* pMatchedKF, BaseSLAM::Optimization::Sim3& gScw, int& nNumProjMatches,
			std::vector<MapPoint*>& vpMPs, std::vector<MapPoint*>& vpMatchedMPs);
		int FindMatchesByProjection(KeyFrame* pCurrentKF, KeyFrame* pMatchedKFw, BaseSLAM::Optimization::Sim3& g2oScw,
			std::set<MapPoint*>& spMatchedMPinOrigin, std::vector<MapPoint*>& vpMapPoints, std::vector<MapPoint*>& vpMatchedMapPoints);

		void MergeLocal(SLAM* sys, MapManager* mpMapManager, KeyFrame* pKF);

		void CorrectLoop(SLAM* system, Map* map, KeyFrame* kf);
		void SearchAndFuse(Map* map, const KeyFrameAndPose& CorrectedPosesMap);
		void SearchAndFuse(const KeyFrameAndPose& CorrectedPosesMap, std::vector<MapPoint*>& vpMapPoints);
		void RunGlobalBundleAdjustment(SLAM* system, Map* map, KeyFrame* kf, int nLoopKF);

		int mnMergeNumCoincidences;
		int mnMergeNumNotFound;
		KeyFrame* mpMergeLastCurrentKF;
		BaseSLAM::Optimization::Sim3 mg2oMergeSlw;
		BaseSLAM::Optimization::Sim3 mg2oMergeSmw;
		BaseSLAM::Optimization::Sim3 mg2oMergeScw;
		KeyFrame* mpMergeMatchedKF;
		std::vector<MapPoint*> mvpMergeMPs;
		std::vector<MapPoint*> mvpMergeMatchedMPs;
		std::vector<KeyFrame*> mvpMergeConnectedKFs;

		BaseSLAM::Optimization::Sim3 mSold_new;
	};
}

#endif