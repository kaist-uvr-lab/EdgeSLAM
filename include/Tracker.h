                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           #ifndef EDGE_SLAM_TRACKER_H
#define EDGE_SLAM_TRACKER_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <ThreadPool.h>

namespace EdgeSLAM {
	class User;
	class SLAM;
	class Frame;
	class KeyFrame;
	class MapPoint;
	class TrackPoint;
	class LocalMapper;
	class Map;
	class LocalMap;
	class Tracker {
	public:
		Tracker();
		virtual ~Tracker();
	public:
		static void CreateNewMap(SLAM* system, const std::string& user);
		static void TrackWithKnownPose(ThreadPool::ThreadPool* pool, SLAM* system, int id, std::string user, double ts);
		static void CreatePointsOXR(KeyFrame* pRefKeyframe, KeyFrame* pCurKeyframe, Frame* pCurFrame, Map* pMap);

		static void TrackSimulation(ThreadPool::ThreadPool* pool, SLAM* system, int id, std::string user, Frame* frame, const cv::Mat& img, double ts);
		static int Track(ThreadPool::ThreadPool* pool, SLAM* system, int id, std::string user, Frame* frame, double ts);
		static bool TrackWithPrevFrame(Frame* prev, Frame* cur, float thMaxDesc, float thMinDesc);
		static bool  TrackWithLocalMap(LocalMap* localMap, User* user, Frame* cur, int& ninlier, float thMaxDesc, float thMinDesc);
		static bool TrackWithKeyFrame(KeyFrame* ref, Frame* cur);
		static int  Relocalization(Map* map, User* user, Frame* cur, float thMinDesc);

		static void UpdateDeviceGyro(SLAM* system, std::string user, int id);
		static void ProcessDevicePosition(SLAM* system, std::string user, int id, double ts);
		static void SendTrackingResults(SLAM* system, User* user, int nFrameID, int n, cv::Mat R, cv::Mat t);
		static void SendFrameInformationForRecon(SLAM* system, int id, std::string userName, const cv::Mat& T, float fx, float fy, float cx, float cy, const std::vector<KeyFrame*>& kfs);
		static void SendDeviceTrackingData(SLAM* system, std::string userName, const cv::Mat& data, int id, double ts);
		static void SendLocalMap(EdgeSLAM::SLAM* SLAM, std::string user, int id);
		static void GenerateReferenceFrameForSync(EdgeSLAM::SLAM* SLAM, EdgeSLAM::User *pUser, EdgeSLAM::Frame* frame, cv::Mat& data, int id, long long ts);
		static void GenerateLocalMapForSync(EdgeSLAM::SLAM* SLAM, EdgeSLAM::User* pUser, cv::Mat& data, int id, long long ts);
		//static void SendDeviceTrackingData(SLAM* system, std::string userName, Frame* frame, int nInlier, int id, double ts);

		static void UpdateLastFrame(Frame* pPrev, Map* MAP, const float& thDepth, const int& nLastKeyFrameId, std::vector<MapPoint*>& vpTempMPs);

	private:
		static int  UpdateVisiblePoints(Frame* cur, std::vector<MapPoint*> vpLocalMPs, std::vector<TrackPoint*> vpLocalTPs);
		static int  UpdateFoundPoints(Frame* cur, bool bOnlyTracking = false);
		static bool NeedNewKeyFrame(Map* map, LocalMapper* mapper, Frame* cur, KeyFrame* ref, int nMatchesInliers, int nLastKeyFrameId, int nLastRelocFrameID, bool bOnlyTracking = false, int nMaxFrames = 30, int nMinFrames = 0);
		static void CreateNewKeyFrame(ThreadPool::ThreadPool* pool, SLAM* system, Map* map, LocalMapper* mapper, Frame* cur, User* user);
	};
}

#endif