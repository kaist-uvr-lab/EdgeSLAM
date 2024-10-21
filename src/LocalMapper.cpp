#include <LocalMapper.h>
#include <SLAM.h>
#include <Camera.h>
#include <LoopCloser.h>
#include <LoopCloserV3.h>
#include <KeyFrame.h>
#include <Frame.h>
#include <MapPoint.h>
#include <Map.h>
#include <FeatureTracker.h>
#include <SearchPoints.h>
#include <Optimizer.h>
#include <Plane.h>
#include <Utils.h>
#include <Utils_Geometry.h>
#include <WebAPI.h>
#include <chrono>
#include <User.h>



namespace EdgeSLAM {
	LocalMapper::LocalMapper()
	{}
	LocalMapper::~LocalMapper(){}

	void LocalMapper::OXRMapping(ThreadPool::ThreadPool* pool, SLAM* system, Map* map, KeyFrame* targetKF) {

		std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();
		long long ts = start.time_since_epoch().count();

		map->mnNumMappingFrames++;
		auto pMapper = system->mpLocalMapper;
		pMapper->ProcessNewKeyFrame(map, targetKF);
		pMapper->MapPointCulling(map, targetKF);
		pMapper->CreateNewMapPoints(map, targetKF, ts);
		pMapper->CreateNewMapPointsWithDepth(map, targetKF, ts);

		if (map->mnNumMappingFrames == 1)
			pMapper->SearchInNeighbors(map, targetKF);

		map->mbAbortBA = false;
		if (map->mnNumMappingFrames == 1 && !map->stopRequested())
		{
			pMapper->KeyFrameCulling(map, targetKF);
		}
		system->mpLoopCloser->DetectLoop(system, map, targetKF);
		map->mnNumMappingFrames--;
	}
	/*void LocalMapper::SemanticProcessMapping(SLAM* system, Map* map, KeyFrame* targetKF) {
		auto pMapper = system->mpLocalMapper;
		pMapper->SearchInNeighbors(map, targetKF);
	}*/
	void LocalMapper::ProcessMapping(ThreadPool::ThreadPool* pool, SLAM* system, Map* map, KeyFrame* targetKF, bool bBA) {

		std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();
		long long ts = start.time_since_epoch().count();
		
		map->mnNumMappingFrames++;
		auto pMapper = system->mpLocalMapper;
		pMapper->ProcessNewKeyFrame(map, targetKF);
		pMapper->MapPointCulling(map, targetKF);
		pMapper->CreateNewMapPoints(map, targetKF, ts);
		pMapper->CreateNewMapPointsWithDepth(map, targetKF, ts);
		if(map->mnNumMappingFrames == 1)
			pMapper->SearchInNeighbors(map, targetKF);
		
		map->mbAbortBA = false;
		if (map->mnNumMappingFrames == 1 && !map->stopRequested() && bBA)
		{
			if (map->GetNumKeyFrames() > 2 ) {
				Optimizer::LocalBundleAdjustment(targetKF, &map->mbAbortBA, map, ts);
			}
			pMapper->KeyFrameCulling(map, targetKF);
		}
	
		pool->EnqueueJob(LoopCloserV3::ProcessLoopClosing, system, map, targetKF);
		map->mnNumMappingFrames--;
	}
	
	void LocalMapper::SendLocalMap(SLAM* system, KeyFrame* targetKF, long long ts) {
		
		std::string src = targetKF->sourceName;
		if (!system->CheckUser(src))
			return;
		auto user = system->GetUser(src);
		user->mnUsed++;
		long long lastSendedTime = user->mnLastSendedTime;;

		const int nn = 20;
		const std::vector<KeyFrame*> vpNeighKFs = targetKF->GetBestCovisibilityKeyFrames(nn);

		std::set<EdgeSLAM::MapPoint*> spLocalMPs;
		std::vector<EdgeSLAM::MapPoint*> vpLocalMPs;

		//pts에 맵포인트 id와 3차원 위치 민 맥스 노말 추가
		//4 + 12 + 4 + 4 + 12 = 36바이트가 필요함.(디스크립터 제외), 디스크립터는 32바이트임.
		cv::Mat pts = cv::Mat::zeros(0, 1, CV_32FC1);
		cv::Mat desc = cv::Mat::zeros(0, 1, CV_8UC1);

		int nInput = 0;

		for (std::vector<EdgeSLAM::KeyFrame*>::const_iterator itKF = vpNeighKFs.begin(), itEndKF = vpNeighKFs.end(); itKF != itEndKF; itKF++)
		{
			EdgeSLAM::KeyFrame* pKFi = *itKF;
			if (!pKFi)
				continue;
			const std::vector<EdgeSLAM::MapPoint*> vpMPs = pKFi->GetMapPointMatches();

			int nInputTemp = 0;
			for (std::vector<EdgeSLAM::MapPoint*>::const_iterator itMP = vpMPs.begin(), itEndMP = vpMPs.end(); itMP != itEndMP; itMP++)
			{
				EdgeSLAM::MapPoint* pMPi = *itMP;
				if (!pMPi || pMPi->isBad() || spLocalMPs.count(pMPi))
					continue;
				///추가 데이터
				float id = (float)pMPi->mnId;
				float minDist = pMPi->GetMinDistanceInvariance()/0.8;
				float maxDist = pMPi->GetMaxDistanceInvariance()/1.2;
				cv::Mat temp = cv::Mat::zeros(3, 1, CV_32FC1);
				temp.at<float>(0) = id;
				temp.at<float>(1) = minDist;
				temp.at<float>(2) = maxDist;

				if (ts > lastSendedTime)
				{
					vpLocalMPs.push_back(pMPi);
					spLocalMPs.insert(pMPi);

					pts.push_back(temp);
					pts.push_back(pMPi->GetWorldPos());
					pts.push_back(pMPi->GetNormal());
					desc.push_back(pMPi->GetDescriptor().t());
				}

				/*if (nInput == 0) {
					nInputTemp += 52;
				}*/
			}
			/*if (nInput == 0)
				nInput = nInputTemp;*/

		}

		user->mnLastSendedTime = ts;
		user->mnUsed--;


		//256 x 1비트라 8로 나누면 32 바이트로 표현이 가능함.
		//4바이트 실수형에 강제로 복사하는 것이기 때문에 32 바이트 디스크립터는 8개의 실수로 표현이 가능함.
		cv::Mat converted_desc = cv::Mat::zeros(vpLocalMPs.size() * 8, 1, CV_32FC1);
		std::memcpy(converted_desc.data, desc.data, desc.rows);
		pts.push_back(converted_desc);

		WebAPI API("143.248.6.143", 35005);
		std::stringstream ss;
		ss << "/Upload?keyword=UpdatedLocalMap&id=" << targetKF->mnFrameId << "&src=" << targetKF->sourceName;
		//std::chrono::high_resolution_clock::time_point s = std::chrono::high_resolution_clock::now();
		auto res = API.Send(ss.str(), pts.data, pts.rows * sizeof(float));

	}

	//현재 이용안함
	//imageDatas는 인코딩 된 정보로 변경
	void LocalMapper::SendKeyFrameInformation(EdgeSLAM::SLAM* system, std::string name, Map* map, KeyFrame* targetKF) {
		
		auto pUser = system->GetUser(targetKF->sourceName);
		if (!pUser)
			return;
		pUser->mnUsed++;
		//이미지, 포즈, fx, fy 전송
		////MP와 인접 MP 정보 전송
		WebAPI API("143.248.6.143", 35005);
		std::stringstream ss;
		
		cv::Mat T = targetKF->GetPose();
		cv::Mat data = cv::Mat::zeros(24, 1, CV_32FC1); //inlier, pose + point2f, octave, angle, point3f
		//12+4+7+1(연결 KF 수)
		int nDataIdx = 0;
		data.at<float>(nDataIdx++) = T.at<float>(0, 0);
		data.at<float>(nDataIdx++) = T.at<float>(0, 1);
		data.at<float>(nDataIdx++) = T.at<float>(0, 2);
		data.at<float>(nDataIdx++) = T.at<float>(1, 0);
		data.at<float>(nDataIdx++) = T.at<float>(1, 1);
		data.at<float>(nDataIdx++) = T.at<float>(1, 2);
		data.at<float>(nDataIdx++) = T.at<float>(2, 0);
		data.at<float>(nDataIdx++) = T.at<float>(2, 1);
		data.at<float>(nDataIdx++) = T.at<float>(2, 2);
		data.at<float>(nDataIdx++) = T.at<float>(0, 3);
		data.at<float>(nDataIdx++) = T.at<float>(1, 3);
		data.at<float>(nDataIdx++) = T.at<float>(2, 3);
		data.at<float>(nDataIdx++) = targetKF->fx;
		data.at<float>(nDataIdx++) = targetKF->fy;
		data.at<float>(nDataIdx++) = targetKF->cx;
		data.at<float>(nDataIdx++) = targetKF->cy;

		auto kfs = targetKF->GetBestCovisibilityKeyFrames(7);
		data.at<float>(nDataIdx++) = (float)kfs.size();
		for (int i = 0; i < kfs.size(); i++) {
			auto pKF = kfs[i];
			data.at<float>(nDataIdx++) = (float)pKF->mnId;
		}
		
		cv::Mat encoded = pUser->ImageDatas.Get(targetKF->mnFrameId);
		
		size_t len = sizeof(float)*(data.rows) + sizeof(char)*encoded.rows;
		unsigned char* vdata = (unsigned char*)malloc(len);
		memcpy(vdata, data.data, sizeof(float)*(data.rows));
		memcpy(vdata+96, encoded.data, sizeof(char)*encoded.rows);
		//encoded.convertTo(encoded, CV_32FC1);
		//cv::vconcat(data, encoded, data);
		
		pUser->mnUsed--;
		ss << "/Upload?keyword=NewKeyFrame&id=" << targetKF->mnId << "&src=" << name;// << "&type2=" << user->userName;
		auto res = API.Send(ss.str(), vdata, len);
		free(vdata);
	}

	void LocalMapper::ProcessNewKeyFrame(Map* map, KeyFrame* targetKF) {
		
		targetKF->ComputeBoW();
		const std::vector<MapPoint*> vpMapPointMatches = targetKF->GetMapPointMatches();

		for (size_t i = 0; i<vpMapPointMatches.size(); i++)
		{
			MapPoint* pMP = vpMapPointMatches[i];
			if (pMP)
			{
				if (!pMP->isBad())
				{
					if (!pMP->IsInKeyFrame(targetKF))
					{
						pMP->AddObservation(targetKF, i);
						pMP->UpdateNormalAndDepth();
						pMP->ComputeDistinctiveDescriptors();
					}
				}
			}
		}
		/*if (targetKF->mpCamera->mSensor == Sensor::RGBD) {
			targetKF->ScaleAdjustment();
		}*/
		// Update links in the Covisibility Graph
		targetKF->UpdateConnections();

		// Insert Keyframe in Map
		map->AddKeyFrame(targetKF);
	}

	void LocalMapper::MapPointCulling(Map* map, KeyFrame* targetKF)
	{
		// Check Recent Added MapPoints
		std::list<MapPoint*>::iterator lit = map->mlpNewMPs.begin();
		const unsigned long int nCurrentKFid = targetKF->mnId;

		const int cnThObs = 2;

		while (lit != map->mlpNewMPs.end())
		{
			MapPoint* pMP = *lit;
			if (pMP->isBad())
			{
				lit = map->mlpNewMPs.erase(lit);
			}
			else if (((int)nCurrentKFid - (int)pMP->mnFirstKFid) >= 2 && pMP->GetFoundRatio() < 0.25f)
			{
				pMP->SetBadFlag();
				lit = map->mlpNewMPs.erase(lit);
			}
			else if (((int)nCurrentKFid - (int)pMP->mnFirstKFid) >= 2 && pMP->Observations() <= cnThObs)
			{
				pMP->SetBadFlag();
				lit = map->mlpNewMPs.erase(lit);
			}
			else if (((int)nCurrentKFid - (int)pMP->mnFirstKFid) >= 3)
				lit = map->mlpNewMPs.erase(lit);
			else
				lit++;
		}
	}
	void LocalMapper::CreateNewMapPointsWithPlane(SLAM* system, std::string name, Map* map, KeyFrame* targetKF, long long ts, float th) {
		
		std::vector<std::pair<float, int> > vDepthIdx;
		vDepthIdx.reserve(targetKF->N);

		int nnew = 0;
		int thnew = 100;
		auto mvpMPs = targetKF->mvpMapPoints.get();
		for (int i = 0; i < targetKF->N; i++) {
			auto pMPi = mvpMPs[i];
			if (pMPi && !pMPi->isBad())
				continue;
			if (targetKF->mvLabel[i] <= 0)
				continue;
			if (targetKF->mvDepth[i] < 0.0)
				continue;
			vDepthIdx.push_back(std::make_pair(targetKF->mvDepth[i], i));
		}

		if (!vDepthIdx.empty())
		{
			int nnew = 0;
			int thnew = 100;

			sort(vDepthIdx.begin(), vDepthIdx.end());
			int idx = (vDepthIdx.size() - 1) / 2;
			float medianDepth = vDepthIdx[idx].first * th;
			//std::cout << "median depth = " << vDepthIdx[idx].first << " " << th << " " << medianDepth << std::endl;
			cv::Mat mat;

			cv::Mat Rwc = targetKF->GetRotation().t();
			cv::Mat twc = targetKF->GetCameraCenter();
			cv::Mat matPointData;
			for (size_t j = 0; j < vDepthIdx.size(); j++)
			{
				int i = vDepthIdx[j].second;
				cv::Mat x3D = targetKF->UnprojectStereo(i, Rwc, twc);
				EdgeSLAM::MapPoint* pNewMP = new EdgeSLAM::MapPoint(x3D, targetKF, map, ts);
				pNewMP->AddObservation(targetKF, i);
				targetKF->AddMapPoint(pNewMP, i);
				pNewMP->ComputeDistinctiveDescriptors();
				pNewMP->UpdateNormalAndDepth();
				pNewMP->mnLabelID = targetKF->mvLabel[i];
				map->AddMapPoint(pNewMP);
				map->mlpNewMPs.push_back(pNewMP);
				nnew++;
				mat.push_back(x3D.t());
				if (vDepthIdx[j].first > medianDepth)// && nnew > thnew)
					break;
				system->RegistVisualData(name, "MapPoints", mat);
			}

		}
	}
	void LocalMapper::CreateNewMapPointsWithDepth(Map* map, KeyFrame* targetKF, long long ts)
	{
		if (targetKF->mpCamera->mCamSensor == BaseSLAM::CameraSensor::MONOCULAR)
			return;
		cv::Mat Rwc = targetKF->GetRotation().t();
		cv::Mat twc = targetKF->GetCameraCenter();

		std::vector<std::pair<float, int> > vDepthIdx;
		vDepthIdx.reserve(targetKF->N);

		int nnew = 0;
		int thnew = 100;
		auto mvpMPs = targetKF->mvpMapPoints.get();
		for (int i = 0; i < targetKF->N; i++) {
			auto pMPi = mvpMPs[i];
			if (pMPi && !pMPi->isBad())
				continue;
			if (targetKF->mvDepth[i] < 0.0)
				continue;
			vDepthIdx.push_back(std::make_pair(targetKF->mvDepth[i], i));
		}
		if (!vDepthIdx.empty())
		{
			sort(vDepthIdx.begin(), vDepthIdx.end());

			for (size_t j = 0; j < vDepthIdx.size(); j++)
			{
				int i = vDepthIdx[j].second;
				cv::Mat x3D = targetKF->UnprojectStereo(i, Rwc, twc);
				MapPoint* pNewMP = new MapPoint(x3D, targetKF, map, ts);
				pNewMP->AddObservation(targetKF, i);
				targetKF->AddMapPoint(pNewMP, i);
				pNewMP->ComputeDistinctiveDescriptors();
				pNewMP->UpdateNormalAndDepth();
				map->AddMapPoint(pNewMP);
				map->mlpNewMPs.push_back(pNewMP);
				nnew++;
				if (vDepthIdx[j].first > targetKF->mThDepth && nnew > thnew)
					break;
			}
		}
	}
	void LocalMapper::CreateNewMapPoints(Map* map, KeyFrame* targetKF, long long ts)
	{
		
		//bool mbMonocular = true;
		bool mbMonocular = targetKF->mpCamera->mCamSensor == BaseSLAM::CameraSensor::MONOCULAR;
		// Retrieve neighbor keyframes in covisibility graph
		
		int nn = 20;
		const std::vector<KeyFrame*> vpNeighKFs = targetKF->GetBestCovisibilityKeyFrames(nn);
		//0.6, false
		//ORBmatcher matcher(0.6, false);

		cv::Mat Rcw1 = targetKF->GetRotation();
		cv::Mat Rwc1 = Rcw1.t();
		cv::Mat tcw1 = targetKF->GetTranslation();
		cv::Mat Tcw1(3, 4, CV_32F);
		Rcw1.copyTo(Tcw1.colRange(0, 3));
		tcw1.copyTo(Tcw1.col(3));
		cv::Mat Ow1 = targetKF->GetCameraCenter();

		const float &fx1 = targetKF->fx;
		const float &fy1 = targetKF->fy;
		const float &cx1 = targetKF->cx;
		const float &cy1 = targetKF->cy;
		const float &invfx1 = targetKF->invfx;
		const float &invfy1 = targetKF->invfy;

		const float ratioFactor = 1.5f*targetKF->mfScaleFactor;

		int nnew = 0;

		// Search matches with epipolar restriction and triangulate
		for (size_t i = 0; i<vpNeighKFs.size(); i++)
		{
			if (i>0 && map->mnNumMappingFrames>1)
				return;

			KeyFrame* pKF2 = vpNeighKFs[i];

			// Check first that baseline is not too short
			cv::Mat Ow2 = pKF2->GetCameraCenter();
			cv::Mat vBaseline = Ow2 - Ow1;
			const float baseline = cv::norm(vBaseline);

			if (!mbMonocular) {
				if (baseline < pKF2->mb){
					continue;
				}
			}
			else {
				const float medianDepthKF2 = pKF2->ComputeSceneMedianDepth(2);
				const float ratioBaselineDepth = baseline / medianDepthKF2;

				if (ratioBaselineDepth < 0.01)
					continue;
			}

			// Compute Fundamental Matrix
			cv::Mat R2 = pKF2->GetRotation();
			cv::Mat t2 = pKF2->GetTranslation();
			cv::Mat F12 = CommonUtils::Geometry::ComputeF12(Rcw1, tcw1, R2, t2, targetKF->K, pKF2->K);

			// Search matches that fullfil epipolar constraint
			std::vector<std::pair<size_t, size_t> > vMatchedIndices;

			SearchPoints::SearchForTriangulation(targetKF, pKF2, F12, vMatchedIndices);
			/*{
				std::unique_lock<std::mutex> lock(mMutexMatches);
				mapKFsMatches[std::make_pair(targetKF->mnId, pKF2->mnId)]=vMatchedIndices;
			}*/
			
			//[std::make_pair(targetKF->mnId, pKF2->mnId)] = vMatchedIndices;

			cv::Mat Rcw2 = pKF2->GetRotation();
			cv::Mat Rwc2 = Rcw2.t();
			cv::Mat tcw2 = pKF2->GetTranslation();
			cv::Mat Tcw2(3, 4, CV_32F);
			Rcw2.copyTo(Tcw2.colRange(0, 3));
			tcw2.copyTo(Tcw2.col(3));

			const float &fx2 = pKF2->fx;
			const float &fy2 = pKF2->fy;
			const float &cx2 = pKF2->cx;
			const float &cy2 = pKF2->cy;
			const float &invfx2 = pKF2->invfx;
			const float &invfy2 = pKF2->invfy;

			// Triangulate each match
			const int nmatches = vMatchedIndices.size();
			
			for (int ikp = 0; ikp<nmatches; ikp++)

			{
				const int &idx1 = vMatchedIndices[ikp].first;
				const int &idx2 = vMatchedIndices[ikp].second;

				const cv::KeyPoint &kp1 = targetKF->mvKeysUn[idx1];
				const cv::KeyPoint &kp2 = pKF2->mvKeysUn[idx2];
				bool bStereo1 = targetKF->mvuRight[idx1] >= 0;
				bool bStereo2 = pKF2->mvuRight[idx2] >= 0;

				// Check parallax between rays
				cv::Mat xn1 = (cv::Mat_<float>(3, 1) << (kp1.pt.x - cx1)*invfx1, (kp1.pt.y - cy1)*invfy1, 1.0);
				cv::Mat xn2 = (cv::Mat_<float>(3, 1) << (kp2.pt.x - cx2)*invfx2, (kp2.pt.y - cy2)*invfy2, 1.0);

				cv::Mat ray1 = Rwc1*xn1;
				cv::Mat ray2 = Rwc2*xn2;
				const float cosParallaxRays = ray1.dot(ray2) / (cv::norm(ray1)*cv::norm(ray2));
				
				float cosParallaxStereo = cosParallaxRays + 1;
				float cosParallaxStereo1 = cosParallaxStereo;
				float cosParallaxStereo2 = cosParallaxStereo;

				if (bStereo1)
					cosParallaxStereo1 = cos(2 * atan2(targetKF->mb / 2, targetKF->mvDepth[idx1]));
				if (bStereo2)
					cosParallaxStereo2 = cos(2 * atan2(pKF2->mb / 2, pKF2->mvDepth[idx2]));
				cosParallaxStereo = std::min(cosParallaxStereo1, cosParallaxStereo2);

				cv::Mat x3D;
				//if(cosParallaxRays > 0 && cosParallaxRays < 0.9998)
				if (cosParallaxRays < cosParallaxStereo && cosParallaxRays>0 && (bStereo1 || bStereo2 || cosParallaxRays < 0.9998))
				{
					// Linear Triangulation Method
					cv::Mat A(4, 4, CV_32F);
					A.row(0) = (xn1.at<float>(0)*Tcw1.row(2) - Tcw1.row(0));
					A.row(1) = xn1.at<float>(1)*Tcw1.row(2) - Tcw1.row(1);
					A.row(2) = (xn2.at<float>(0)*Tcw2.row(2) - Tcw2.row(0));
					A.row(3) = xn2.at<float>(1)*Tcw2.row(2) - Tcw2.row(1);

					cv::Mat w, u, vt;
					cv::SVD::compute(A, w, u, vt, cv::SVD::MODIFY_A | cv::SVD::FULL_UV);

					x3D = vt.row(3).t();

					if (x3D.at<float>(3) == 0)
						continue;

					// Euclidean coordinates
					x3D = x3D.rowRange(0, 3) / x3D.at<float>(3);

				}
				else if (bStereo1 && cosParallaxStereo1 < cosParallaxStereo2)
				{
					x3D = targetKF->UnprojectStereo(idx1, Rwc1, Ow1);
				}
				else if (bStereo2 && cosParallaxStereo2 < cosParallaxStereo1)
				{
					x3D = pKF2->UnprojectStereo(idx2, Rwc2, Ow2);
				}
				else
					continue; //No stereo and very low parallax

				cv::Mat x3Dt = x3D.t();

				//Check triangulation in front of cameras
				float z1 = Rcw1.row(2).dot(x3Dt) + tcw1.at<float>(2);
				if (z1 <= 0)
					continue;

				float z2 = Rcw2.row(2).dot(x3Dt) + tcw2.at<float>(2);
				if (z2 <= 0)
					continue;

				//Check reprojection error in first keyframe
				const float &sigmaSquare1 = targetKF->mvLevelSigma2[kp1.octave];
				const float x1 = Rcw1.row(0).dot(x3Dt) + tcw1.at<float>(0);
				const float y1 = Rcw1.row(1).dot(x3Dt) + tcw1.at<float>(1);
				const float invz1 = 1.0 / z1;

				float u1 = fx1*x1*invz1 + cx1;
				float v1 = fy1*y1*invz1 + cy1;
				float errX1 = u1 - kp1.pt.x;
				float errY1 = v1 - kp1.pt.y;
				if ((errX1*errX1 + errY1*errY1)>5.991*sigmaSquare1)
					continue;

				//Check reprojection error in second keyframe
				const float sigmaSquare2 = pKF2->mvLevelSigma2[kp2.octave];
				const float x2 = Rcw2.row(0).dot(x3Dt) + tcw2.at<float>(0);
				const float y2 = Rcw2.row(1).dot(x3Dt) + tcw2.at<float>(1);
				const float invz2 = 1.0 / z2;
				float u2 = fx2*x2*invz2 + cx2;
				float v2 = fy2*y2*invz2 + cy2;
			 	float errX2 = u2 - kp2.pt.x;
				float errY2 = v2 - kp2.pt.y;
				if ((errX2*errX2 + errY2*errY2)>5.991*sigmaSquare2)
					continue;

				//Check scale consistency
				cv::Mat normal1 = x3D - Ow1;
				float dist1 = cv::norm(normal1);

				cv::Mat normal2 = x3D - Ow2;
				float dist2 = cv::norm(normal2);

				if (dist1 == 0 || dist2 == 0)
					continue;

				const float ratioDist = dist2 / dist1;
				const float ratioOctave = targetKF->mvScaleFactors[kp1.octave] / pKF2->mvScaleFactors[kp2.octave];

				/*if(fabs(ratioDist-ratioOctave)>ratioFactor)
				continue;*/
				if (ratioDist*ratioFactor<ratioOctave || ratioDist>ratioOctave*ratioFactor)
					continue;
				
				//depth test
				/*float d1 = targetKF->mvDepth[idx1];
				float d2 = pKF2->mvDepth[idx2];
				if(d1 >= 0.0)
				std::cout << "depth test = " <<d1<<" "<<z1<<" == " << abs(d1 - z1) << ", " << abs(d2 - z2) << std::endl;*/
				//depth test

				// Triangulation is succesfull
				MapPoint* pMP = new MapPoint(x3D, targetKF, map, ts);

				pMP->AddObservation(targetKF, idx1);
				pMP->AddObservation(pKF2, idx2);

				targetKF->AddMapPoint(pMP, idx1);
				pKF2->AddMapPoint(pMP, idx2);

				pMP->ComputeDistinctiveDescriptors();

				pMP->UpdateNormalAndDepth();

				map->AddMapPoint(pMP);
				map->mlpNewMPs.push_back(pMP);

				nnew++;
			}
		}
		//std::cout << "Depth stereo test = " << n1 << " " << n2 <<" "<<nnew << std::endl;
		//std::cout << "OXR = New MPs = " << nnew << std::endl;
	}

	void LocalMapper::SearchInNeighbors(Map* map, KeyFrame* targetKF)
	{

		// Retrieve neighbor keyframes
		int nn = 20;
		const std::vector<KeyFrame*> vpNeighKFs = targetKF->GetBestCovisibilityKeyFrames(nn);
		std::set<KeyFrame*> spTargetKFs;
		std::vector<KeyFrame*> vpTargetKFs;
		for (std::vector<KeyFrame*>::const_iterator vit = vpNeighKFs.begin(), vend = vpNeighKFs.end(); vit != vend; vit++)
		{
			KeyFrame* pKFi = *vit;
			/*if (pKFi->isBad() || pKFi->mnFuseTargetForKF == targetKF->mnId)
				continue;*/
			if (pKFi->isBad() || spTargetKFs.count(pKFi))
				continue;
			spTargetKFs.insert(pKFi);
			vpTargetKFs.push_back(pKFi);
			pKFi->mnFuseTargetForKF = targetKF->mnId;

			// Extend to some second neighbors
			const std::vector<KeyFrame*> vpSecondNeighKFs = pKFi->GetBestCovisibilityKeyFrames(5);
			for (std::vector<KeyFrame*>::const_iterator vit2 = vpSecondNeighKFs.begin(), vend2 = vpSecondNeighKFs.end(); vit2 != vend2; vit2++)
			{
				KeyFrame* pKFi2 = *vit2;
				/*if (pKFi2->isBad() || pKFi2->mnFuseTargetForKF == targetKF->mnId || pKFi2->mnId == targetKF->mnId)
					continue;*/
				if (pKFi2->isBad() || spTargetKFs.count(pKFi2) || pKFi2->mnId == targetKF->mnId)
					continue;
				pKFi2->mnFuseTargetForKF = targetKF->mnId;
				spTargetKFs.insert(pKFi);
				vpTargetKFs.push_back(pKFi2);
			}
		}
		int Na = 0;
		int Nb = 0;
		// Search matches by projection from current KF in target KFs
		std::vector<MapPoint*> vpMapPointMatches = targetKF->GetMapPointMatches();
		std::set<MapPoint*> spNewDepthMPs;
		for (int i = 0, iend = vpMapPointMatches.size(); i < iend; i++)
		{
			MapPoint* pMP = vpMapPointMatches[i];
			if (!pMP || pMP->isBad())
				continue;
			if (pMP->Observations() == 1 && pMP->mnFirstKFid == targetKF->mnId)
			{
				spNewDepthMPs.insert(pMP);
			}
		}

		for (std::vector<KeyFrame*>::iterator vit = vpTargetKFs.begin(), vend = vpTargetKFs.end(); vit != vend; vit++)
		{
			KeyFrame* pKFi = *vit;
			Na+=SearchPoints::Fuse(pKFi, vpMapPointMatches);
		}

		// Search matches by projection from target KFs in current KF
		std::vector<MapPoint*> vpFuseCandidates;
		//vpFuseCandidates.reserve(vpTargetKFs.size()*vpMapPointMatches.size());

		for (std::vector<KeyFrame*>::iterator vitKF = vpTargetKFs.begin(), vendKF = vpTargetKFs.end(); vitKF != vendKF; vitKF++)
		{
			KeyFrame* pKFi = *vitKF;

			std::vector<MapPoint*> vpMapPointsKFi = pKFi->GetMapPointMatches();

			for (std::vector<MapPoint*>::iterator vitMP = vpMapPointsKFi.begin(), vendMP = vpMapPointsKFi.end(); vitMP != vendMP; vitMP++)
			{
				MapPoint* pMP = *vitMP;
				if (!pMP)
					continue;
				if (pMP->isBad() || pMP->mnFuseCandidateForKF == targetKF->mnId)
					continue;
				pMP->mnFuseCandidateForKF = targetKF->mnId;
				vpFuseCandidates.push_back(pMP);
			}
		}

		int nFused =  SearchPoints::Fuse(targetKF, vpFuseCandidates);
		// Update points
		vpMapPointMatches = targetKF->GetMapPointMatches();
		for (size_t i = 0, iend = vpMapPointMatches.size(); i<iend; i++)
		{
			MapPoint* pMP = vpMapPointMatches[i];
			if (pMP)
			{
				if (!pMP->isBad())
				{
					pMP->ComputeDistinctiveDescriptors();
					pMP->UpdateNormalAndDepth();
				}
			}
		}
		int ntest = 0;
		int ntest2 = 0;
		for (auto iter = spNewDepthMPs.begin(), iend = spNewDepthMPs.end(); iter != iend; iter++) {
			auto pMPi = *iter;
			if (!pMPi || pMPi->isBad()) 
				continue;
			if (pMPi->Observations() == 1){
				pMPi->SetBadFlag();
				ntest++;
			}
			if (pMPi->Observations() > 1)
				ntest2++;
		}
		//std::cout << "new depth mp test err = " <<targetKF->mnId<<" = " << Na << " , " << nFused << "==" << ntest << " " << ntest2 << " " << spNewDepthMPs.size() << std::endl;
		// Update connections in covisibility graph
		targetKF->UpdateConnections();
	}

	void LocalMapper::KeyFrameCulling(Map* map, KeyFrame* targetKF)
	{
		// Check redundant keyframes (only local keyframes)
		// A keyframe is considered redundant if the 90% of the MapPoints it sees, are seen
		// in at least other 3 keyframes (in the same or finer scale)
		// We only consider close stereo points
		std::vector<KeyFrame*> vpLocalKeyFrames = targetKF->GetVectorCovisibleKeyFrames();

		for (std::vector<KeyFrame*>::iterator vit = vpLocalKeyFrames.begin(), vend = vpLocalKeyFrames.end(); vit != vend; vit++)
		{
			KeyFrame* pKF = *vit;
			if (pKF->mnId == map->GetInitKFid() || pKF->isBad())
				continue;
			const std::vector<MapPoint*> vpMapPoints = pKF->GetMapPointMatches();

			int nObs = 3;
			const int thObs = nObs;
			int nRedundantObservations = 0;
			int nMPs = 0;
			for (size_t i = 0, iend = vpMapPoints.size(); i<iend; i++)
			{
				MapPoint* pMP = vpMapPoints[i];
				if (pMP)
				{
					if (!pMP->isBad())
					{
						nMPs++;
						if (pMP->Observations()>thObs)
						{
							const int &scaleLevel = pKF->mvKeysUn[i].octave;
							const std::map<KeyFrame*, size_t> observations = pMP->GetObservations();
							int nObs = 0;
							for (std::map<KeyFrame*, size_t>::const_iterator mit = observations.begin(), mend = observations.end(); mit != mend; mit++)
							{
								KeyFrame* pKFi = mit->first;
								if (pKFi == pKF)
									continue;
								const int &scaleLeveli = pKFi->mvKeysUn[mit->second].octave;

								if (scaleLeveli <= scaleLevel + 1)
								{
									nObs++;
									if (nObs >= thObs)
										break;
								}
							}
							if (nObs >= thObs)
							{
								nRedundantObservations++;
							}
						}
					}
				}
			}

			if (nRedundantObservations>0.9*nMPs)
				pKF->SetBadFlag();
		}
	}

	////thread process

	
	////thread process
}